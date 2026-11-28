# Run from the repository root: julia --project=test -t2 test/runtests.jl
# Inside a `@testset`, `run_suite` gives its items' failures to that testset and returns passed.
# A test that expects a failed item calls `run_suite` outside any `@testset`, as the daemon does.
using Test
using WarmDaemon: WarmDaemon as W

Threads.nthreads() >= 2 || error("run the tests on at least 2 threads: items must run beside each other")

include("stale_tests.jl")
include("runner_tests.jl")
include("request_tests.jl")
include("gate_tests.jl")
include("start_tests.jl")
