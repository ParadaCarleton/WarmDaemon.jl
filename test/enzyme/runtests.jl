# The search for outlived derivatives, in the daemon's stacked environments: Enzyme from the tree's, WarmDaemon from its own.
# Run from the repository root:
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/enzyme -e 'using Pkg; Pkg.instantiate()'
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/enzyme -t2 test/enzyme/runtests.jl
using Test
using Enzyme: Enzyme, Active, Const, Forward, ForwardWithPrimal, Reverse, ReverseWithPrimal, autodiff, autodiff_deferred, Duplicated
using WarmDaemon: WarmDaemon as W

const Ext = Base.get_extension(W, :WarmDaemonEnzymeExt)

@noinline inner(x::Float64)::Float64 = 2x
@noinline middle(x::Float64, depth::Int)::Float64 = depth == 0 ? inner(x) : around(x, depth - 1)
@noinline around(x::Float64, depth::Int)::Float64 = middle(x, depth) + 1
outer(x::Float64)::Float64 = around(x, 2) * x
unrelated(x::Float64)::Float64 = 3x

level_and_slope(f::F, x::Float64) where {F} = (((slope,), level) = autodiff(ReverseWithPrimal, Const(f), Active, Active(x)); (level, slope))
forward_level(f::F, x::Float64) where {F} = last(autodiff(ForwardWithPrimal, Const(f), Duplicated(x, 1.0)))
slope(x::Float64)::Float64 = only(first(autodiff_deferred(Reverse, Const(outer), Active, Active(x))))
second_slope(x::Float64)::Float64 = only(autodiff(Forward, Const(slope), Duplicated(x, 1.0)))

"""Make the functions below `derivatives` forget them, so the next change of the code misses them. Return how many forgot one."""
function hide!(derivatives::Vector{Core.CodeInstance})::Int
    hidden = Base.IdSet{Any}(derivatives)
    return count(collect(keys(Ext.callers_below(derivatives)))) do code
        instance = Base.get_ci_mi(code)
        isdefined(instance, :backedges) || return false
        before = length(instance.backedges)
        filter!(caller -> caller ∉ hidden, instance.backedges)
        length(instance.backedges) < before
    end
end

"""Return what the journal received while `work` ran."""
function journaled(work::Function)::String
    path, io = mktemp()
    journal, W.JOURNAL[] = W.JOURNAL[], io
    try
        work()
    finally
        W.JOURNAL[] = journal
        close(io)
    end
    return read(path, String)
end

@testset "loading Enzyme registers the search" begin
    @test Ext.end_outlived_derivatives! in W.CODE_CHANGE_HOOKS
end

@testset "a derivative that missed a change of its code is compiled again" begin
    x = 1.5
    @test level_and_slope(outer, x) == (outer(x), 4x + 3)
    @test forward_level(outer, x) == outer(x)
    @test second_slope(x) == 4
    @test level_and_slope(unrelated, x) == (unrelated(x), 3)
    @test isempty(journaled(W.announce_code_change!))
    @test hide!(Ext.open_derivatives()) > 0
    @eval @noinline inner(x::Float64)::Float64 = 5x
    # The fault: the level still comes from the replaced function.
    @test (@invokelatest level_and_slope(outer, x))[1] != @invokelatest outer(x)
    report = journaled(W.announce_code_change!)
    @test occursin("outlived their code", report) && occursin("outer", report) && !occursin("unrelated", report)
    @test (@invokelatest level_and_slope(outer, x)) == ((@invokelatest outer(x)), 10x + 3)
    @test (@invokelatest forward_level(outer, x)) == @invokelatest outer(x)
    @test (@invokelatest second_slope(x)) == 10
    @test isempty(journaled(W.announce_code_change!))
end

@testset "a change that Julia passes on leaves nothing to end" begin
    @eval @noinline inner(x::Float64)::Float64 = 7x
    @test isempty(journaled(W.announce_code_change!))
    @test (@invokelatest level_and_slope(outer, 1.5)) == ((@invokelatest outer(1.5)), 14 * 1.5 + 3)
end
