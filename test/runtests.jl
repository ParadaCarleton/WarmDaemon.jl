# Run from the repository root: julia --project=test -t2 test/runtests.jl
# Inside a `@testset`, `run_suite` also gives its items' failures to that testset.
# A test that expects a failed item runs it outside any `@testset`, or inside a testset it never finishes.
using Test
using WarmDaemon: WarmDaemon as W

Threads.nthreads() >= 2 || error("run the tests on at least 2 threads: items must run beside each other")

include("test_order_tests.jl")
include("serial_gate_tests.jl")
include("runner_tests.jl")
include("request_tests.jl")
include("gate_tests.jl")
include("start_tests.jl")
include("governor_tests.jl")
