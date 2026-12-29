"""Run `f` with empty kernel lists and the compiler `compile`, then restore both."""
function with_kernels(f::Function, compile::Union{Nothing, Function} = nothing)::Any
    compiler, path = W.Kernels.COMPILER[], W.Kernels.PATH[]
    try
        W.Kernels.COMPILER[] = () -> compile
        return f()
    finally
        W.Kernels.COMPILER[], W.Kernels.PATH[] = compiler, path
        foreach(empty!, (W.Kernels.LISTED, W.Kernels.USES, W.Kernels.UNUSED))
        W.Kernels.DIRTY[] = false
    end
end

"""Note one launch of `callee` with `arguments` by `item`."""
launch(item::AbstractString, callee::Function, arguments::Type; options...)::Nothing =
    Base.ScopedValues.with(() -> W.Kernels.note_use!(typeof(callee), arguments, values(options)), W.Kernels.ITEM => String(item))

"""List one kernel of the item `sums` and one of the item `sines`."""
function list_two()::Nothing
    launch("sums", sum, Tuple{Vector{Float32}, Val{12}}; name = nothing, always_inline = false)
    launch("sines", sin, Tuple{NamedTuple{(:left, :right), Tuple{Float32, Base.OneTo{Int}}}})
    return W.Kernels.record!(Set{String}())
end

@testset "a kernel's text reads back as the same types" begin
    parts = Any[typeof(sum), Tuple{Vector{Float32}, Val{12}}, typeof(W.TestOrder.load!), Tuple{W.TestRequest},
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
    @test_throws ArgumentError W.Kernels.read_part("identity(1)")
    @test_throws ArgumentError W.Kernels.read_part("(threads = identity(32),)")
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
        @test (@test_logs (:warn, r"could not compile a listed kernel") W.Kernels.compile_listed!(broken, kernel)) === false
        @test isempty(W.Kernels.LISTED["sums"])
        @test length(W.Kernels.LISTED["sines"]) == 1
        W.Kernels.record!(Set{String}())
        empty!(W.Kernels.LISTED)
        W.Kernels.load!(path)
        @test Set(keys(W.Kernels.LISTED)) == Set(["sines"])
    end
end

@testset "a kernel that its passing item no longer launches leaves the lists" begin
    with_kernels(Returns(true)) do
        list_two()
        W.Kernels.finish!(W.Kernels.compile_ahead(["sums", "sines"]))
        launch("sines", sin, Tuple{NamedTuple{(:left, :right), Tuple{Float32, Base.OneTo{Int}}}})
        W.Kernels.record!(Set(["sines"]))  # `sums` failed, perhaps before its launch
        @test length(W.Kernels.LISTED["sums"]) == length(W.Kernels.LISTED["sines"]) == 1
        W.Kernels.record!(Set(["sums", "sines"]))
        @test isempty(W.Kernels.LISTED["sums"])
        @test length(W.Kernels.LISTED["sines"]) == 1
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
