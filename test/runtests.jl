# Run from the repository root: julia --project=test -t2 test/runtests.jl
# The runner tests call `run_suite` at depth 0, as the daemon does: inside a `@testset` its summary would not throw.
using Test
using WarmDaemon: WarmDaemon as W

Threads.nthreads() >= 2 || error("run the tests on at least 2 threads: items must run beside each other")

include("stale_tests.jl")
include("runner_tests.jl")
include("request_tests.jl")
include("gate_tests.jl")
include("start_tests.jl")
