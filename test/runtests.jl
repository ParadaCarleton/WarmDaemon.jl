# Run from the repository root: julia --project=test -t2 test/runtests.jl
# Inside a `@testset`, `run_suite` also gives its items' failures to that testset.
# A test that expects a failed item runs it outside any `@testset`, or inside a testset it never finishes.
using Test
using WarmDaemon: WarmDaemon as W

Threads.nthreads() >= 2 || error("run the tests on at least 2 threads: items must run beside each other")

@testset "the checkout manifest matches the project sources" begin
    @test W.Pkg.is_manifest_current(pkgdir(W)) === true
end

@testset "Mooncake compatibility requires the cache reset API" begin
    project = W.TOML.parsefile(joinpath(pkgdir(W), "Project.toml"))
    compatible = W.Pkg.Types.semver_spec(project["compat"]["Mooncake"])
    @test v"0.5.26" ∉ compatible
    @test v"0.5.27" ∈ compatible
end

include("test_order_tests.jl")
include("kernels_tests.jl")
include("runner_tests.jl")
include("request_tests.jl")
include("gate_tests.jl")
include("start_tests.jl")
include("signal_tests.jl")
include("governor_tests.jl")
include("usage_sampling_tests.jl")
include("usage_tests.jl")
include("unwind_cache_tests.jl")
