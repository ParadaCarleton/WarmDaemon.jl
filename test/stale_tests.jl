using WarmDaemon: stale_references

module Toy
module Cause
struct T
    code::Int
end
end
struct Holder
    cause::Cause.T
    many::Vector{Union{Nothing, Cause.T}}
end
describe(cause::Cause.T)::Int = cause.code
abstract type Shape end
const Pair2 = Tuple{Vararg{Int}}
end

@testset "stale type references" begin
    @test isempty(Base.invokelatest(stale_references, [Toy]))
    Core.eval(Toy.Cause, :(struct T
        code::Int
        extra::Int
    end))
    messages = Base.invokelatest(stale_references, [Toy])
    @test any(contains("field Main.Toy.Holder.cause"), messages)
    @test any(contains("field Main.Toy.Holder.many"), messages)
    @test any(contains("method describe"), messages)
end

module Replaced
module Inner
struct T end
end
struct Holder
    inner::Inner.T
end
end

@testset "replaced module" begin
    @test isempty(Base.invokelatest(stale_references, [Replaced]))
    Core.eval(Replaced, :(module Inner
    struct T
        x::Int
    end
    end))
    @test any(contains("field Main.Replaced.Holder.inner"), Base.invokelatest(stale_references, [Replaced]))
end

module Rich
module Cause
struct T
    code::Int
end
end
const Maybe = Union{Nothing, Cause.T}
const Default = Cause.T(1)
abstract type Base1{X} end
struct Tag{X <: Cause.T} end
struct Functor end
(::Functor)(cause::Cause.T) = cause.code
struct ParamFunctor{A}
    a::A
end
(::ParamFunctor)(cause::Cause.T) = cause.code
end

@testset "aliases, constants, bounds and functors" begin
    @test isempty(Base.invokelatest(stale_references, [Rich]))
    Core.eval(Rich.Cause, :(struct T
        code::Int
        extra::Int
    end))
    messages = join(Base.invokelatest(stale_references, [Rich]), "\n")
    for expected in ("binding Main.Rich.Maybe", "binding Main.Rich.Default", "binding Main.Rich.Tag", "method Functor", "method ParamFunctor")
        @test occursin(expected, messages)
    end
end

@testset "union alias replacing a struct" begin
    Core.eval(Rich.Cause, :(const T = Union{Int, Nothing}))
    @test any(contains("binding Main.Rich.Default"), Base.invokelatest(stale_references, [Rich]))
end

@testset "tracked outer constructor after a bound type changes" begin
    mktempdir(pwd()) do tree
        package = joinpath(tree, "StaleConstructor")
        source = joinpath(package, "src")
        mkpath(source)
        write(joinpath(package, "Project.toml"), "name = \"StaleConstructor\"\nuuid = \"$(Base.UUID(rand(UInt128)))\"\nversion = \"0.1.0\"\n")
        write(joinpath(source, "StaleConstructor.jl"), "__precompile__(false)\nmodule StaleConstructor\ninclude(\"a.jl\")\ninclude(\"b.jl\")\nend\n")
        path = joinpath(source, "a.jl")
        write(path, "struct A{T <: Real}\n    x::Int\nend\n")
        b_path = joinpath(source, "b.jl")
        write(b_path, "struct B{T <: Real, P <: A{T}}\n    a::P\n    x::T\nend\nfunction B(a::A{T})::B where {T <: Real}\n    B(a, one(T))\nend\n")
        push!(LOAD_PATH, tree)
        try
            package_module = Base.require(Main, :StaleConstructor)
            @test Base.invokelatest() do
                package_module.B(package_module.A{Float64}(1)).x == 1.0
            end
            W.record_stamps!(tree)
            write(b_path * ".new", read(b_path, String) * "marker() = 1\n")
            mv(b_path * ".new", b_path; force = true)
            @test W.revise_gate(tree) === nothing
            write(path * ".new", "struct A{T <: Real}\n    x::Float64\nend\n")
            mv(path * ".new", path; force = true)
            reason = W.revise_gate(tree)
            @test reason === nothing
            Core.eval(package_module, :(struct B{T <: Real, P <: A{T}}
                a::P
                x::T
                y::Int
            end))
            @test_throws MethodError Base.invokelatest() do
                package_module.B(package_module.A{Float64}(1.0))
            end
            @test isempty(Base.invokelatest(stale_references, [package_module]))
            messages = Base.invokelatest(W.stale_tracked_methods, tree)
            @test any(message -> occursin("tracked method", message) && occursin("b.jl", message) && occursin("B", message), messages)
            marker = Base.invokelatest(getglobal, package_module, :marker)
            Base.delete_method(Base.invokelatest(which, marker, Tuple{}))
            messages = Base.invokelatest(W.stale_tracked_methods, tree)
            @test any(message -> occursin("marker", message) && occursin("has no live method", message), messages)
        finally
            filter!(!=(tree), LOAD_PATH)
        end
    end
end

@testset "type names inside Type{T}" begin
    found = Set{Core.TypeName}()
    W.type_names!(found, Base.IdSet{Any}(), Tuple{Type{Int8}, Type{Vector{UInt16}}})
    @test Int8.name in found && Array.body.body.name in found && UInt16.name in found
end
