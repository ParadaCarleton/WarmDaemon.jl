# The search for outlived derivatives, in the daemon's stacked environments: Enzyme from the tree's, WarmDaemon from its own.
# Run from the repository root:
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/enzyme -e 'using Pkg; Pkg.instantiate()'
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/enzyme -t2 test/enzyme/runtests.jl
using Test
using Enzyme: Enzyme, Active, Annotation, Const, EnzymeRules, Forward, ForwardWithPrimal, Reverse, ReverseWithPrimal, autodiff, autodiff_deferred, Duplicated
using WarmDaemon: WarmDaemon as W

const Ext = Base.get_extension(W, :WarmDaemonEnzymeExt)

@noinline inner(x::Float64)::Float64 = 2x
@noinline middle(x::Float64, depth::Int)::Float64 = depth == 0 ? inner(x) : around(x, depth - 1)
@noinline around(x::Float64, depth::Int)::Float64 = middle(x, depth) + 1
outer(x::Float64)::Float64 = around(x, 2) * x
unrelated(x::Float64)::Float64 = 3x

double(x::Float64)::Float64 = 2x
widened(x::Number)::Float64 = 2x
narrowed(x::Number)::Float64 = 7x
narrowed(x::Float64)::Float64 = 2x
@noinline square(x::Float64)::Float64 = x^2
squared(x::Float64)::Float64 = square(x) + x
EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(square)}, ::Type{<:Annotation}, x::Active{Float64}) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? square(x.val) : nothing, nothing, x.val)
EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(square)}, dret::Active, tape, x::Active{Float64}) = (2tape * dret.val,)
@noinline cube(x::Float64)::Float64 = x^3
cubed(x::Float64)::Float64 = cube(x) + x
@noinline weight()::Float64 = 1.0
@noinline triple(x::Float64)::Float64 = 3x
tripled(x::Float64)::Float64 = triple(x) + x
EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(triple)}, ::Type{<:Annotation}, x::Active{Float64}) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? triple(x.val) : nothing, nothing, nothing)
EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(triple)}, dret::Active, tape, x::Active{Float64}) = (3weight() * dret.val,)
@noinline fourth(x::Float64)::Float64 = x^4
fourthed(x::Float64)::Float64 = fourth(x) + x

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

"""Make all code and the method table forget `derivatives`, so no change of any code reaches them."""
function hide_all!(derivatives::Vector{Core.CodeInstance})::Nothing
    hidden, seen, waiting = Base.IdSet{Any}(derivatives), Base.IdSet{Any}(), copy(derivatives)
    while !isempty(waiting)
        code = pop!(waiting)
        code in seen && continue
        push!(seen, code)
        for edge in code.edges
            edge isa Core.CodeInstance && push!(waiting, edge)
            instance = edge isa Core.CodeInstance ? Base.get_ci_mi(edge) : edge
            instance isa Core.MethodInstance && isdefined(instance, :backedges) && filter!(caller -> caller ∉ hidden, instance.backedges)
        end
    end
    forget!(Core.methodtable.backedges, hidden)
    return nothing
end

"""Remove `hidden` from the method table's nested list of callers."""
function forget!(entries::AbstractVector, hidden::Base.IdSet{Any})::Nothing
    for index in eachindex(entries)
        isassigned(entries, index) || continue
        entry = entries[index]
        if entry isa Memory{Any}
            forget!(entry, hidden)
        elseif entry isa Vector{Any}
            filter!(caller -> caller ∉ hidden, entry)
        elseif entry isa Core.CodeInstance && entry in hidden
            entries[index] = nothing
        end
    end
    return nothing
end

slope_at(f::F, x::Float64) where {F} = level_and_slope(f, x)[2]

@testset "a derivative is compiled again after a change of its own function or of code below a rule" begin
    @test (slope_at(double, 2.0), slope_at(narrowed, 2.0), slope_at(widened, 2.0), slope_at(tripled, 1.0), slope_at(fourthed, 1.0)) == (2, 2, 2, 4, 5)
    @test isempty(journaled(W.announce_code_change!))
    hide_all!(Ext.open_derivatives())
    @eval double(x::Float64)::Float64 = 5x
    Base.delete_method(which(narrowed, (Float64,)))
    @eval widened(x::Float64)::Float64 = 9x
    @eval @noinline weight()::Float64 = 10.0
    report = journaled(W.announce_code_change!)
    @test all(name -> occursin(name, report), ("double", "narrowed", "widened", "tripled")) && !occursin("fourthed", report)
    @test (@invokelatest slope_at(double, 2.0)) == 5
    @test (@invokelatest slope_at(narrowed, 2.0)) == 7
    @test (@invokelatest slope_at(widened, 2.0)) == 9
    @test (@invokelatest slope_at(tripled, 1.0)) == 31
    @test (@invokelatest slope_at(fourthed, 1.0)) == 5
    @test isempty(journaled(W.announce_code_change!))
end

# Enzyme makes each derivative depend on all rules, so a new rule ends the derivatives of functions without one too.
@testset "a derivative is compiled again after a rule is $change" for (change, f, x, before, after, rule) in (
        ("replaced", squared, 3.0, 7, 301, :(EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(square)}, dret::Active, tape, x::Active{Float64}) = (100tape * dret.val,))),
        ("added", cubed, 2.0, 13, 1, :(EnzymeRules.inactive(::typeof(cube), ::Vararg)::Nothing = nothing)))
    @test (@invokelatest slope_at(f, x)) == before
    @test isempty(journaled(W.announce_code_change!))
    hide_all!(Ext.open_derivatives())
    Core.eval(@__MODULE__, rule)
    @test occursin(string(nameof(f)), journaled(W.announce_code_change!))
    @test (@invokelatest slope_at(f, x)) == after
    @test isempty(journaled(W.announce_code_change!))
end

@noinline below(x::Float64)::Float64 = 2x
above(x::Float64)::Float64 = below(x) * x

@testset "the search looks past a placeholder that inference left in a caller's edges" begin
    @test slope_at(above, 1.5) == 6
    placeholder(code::Core.CodeInstance)::Core.CodeInstance = ccall(:jl_new_codeinst_uninit, Any, (Any, Any), Base.get_ci_mi(code), code.owner)
    replaced = count(collect(keys(Ext.callers_below(Ext.open_derivatives())))) do code
        edges = Any[edge isa Core.CodeInstance && Ext.is_enzyme_code(edge) && Base.get_ci_mi(edge).def.name === :below ? placeholder(edge) : edge for edge in code.edges]
        any(edge -> edge isa Core.CodeInstance && !isdefined(edge, :edges), edges) || return false
        setfield!(code, :edges, Core.svec(edges...), :release)
        true
    end
    @test replaced > 0
    @test isempty(journaled(W.announce_code_change!))
    hide!(Ext.open_derivatives())
    @eval @noinline below(x::Float64)::Float64 = 5x
    @test occursin("above", journaled(W.announce_code_change!))
    @test (@invokelatest slope_at(above, 1.5)) == 15
end
