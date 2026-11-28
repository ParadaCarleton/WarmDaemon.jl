using WarmDaemon: stale_references, failed_extensions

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

@testset "failed extensions" begin
    extension = Base.ExtensionId(Base.PkgId(Base.UUID(1), "FailedExt"), Base.PkgId(Test), 1, 0)
    @test isempty(failed_extensions([Test]))
    @lock Base.require_lock push!(Base.EXT_DORMITORY_FAILED, extension)
    try
        @test failed_extensions([Test]) == ["FailedExt"]
        @test isempty(failed_extensions([Base]))
    finally
        @lock Base.require_lock filter!(entry -> entry !== extension, Base.EXT_DORMITORY_FAILED)
    end
end
