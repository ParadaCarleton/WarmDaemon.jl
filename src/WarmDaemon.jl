"""
WarmDaemon keeps packages loaded and compiled for one repository.
It applies edits with Revise and runs scripts and test suites from the `warmd` client.
DaemonMode provides the Unix socket, the request module, the output stream and the exit code.
WarmDaemon adds a Revise gate, a test runner and memory management.
"""
module WarmDaemon

using DaemonMode: DaemonMode
using Logging: ConsoleLogger, with_logger
using Pkg: Pkg
using Profile: Profile  # Load before a profile signal can change the world age during a suite.
using Random: Random
using Revise: Revise
using TOML: TOML
using Test: Test, DefaultTestSet, TestSetException

public serve, process_cpu_seconds, run_tree

include("packages.jl")
include("skips.jl")
include("settings.jl")
include("system.jl")
include("test_order.jl")
include("kernels.jl")
include("compile_trace.jl")
include("governor.jl")
include("unwind_cache.jl")
include("usage.jl")
include("runner.jl")
include("instantiate.jl")
include("held_extensions.jl")
include("gate.jl")
include("run_methods.jl")
include("request.jl")
include("serve.jl")

function __init__()::Nothing
    JOURNAL[] = fdio(ccall(:dup, Cint, (Cint,), 2), true)
    push!(Base.include_callbacks, note_include)
    push!(Base.include_callbacks, note_run_include)
    push!(Base.package_callbacks, note_loaded_package)
    return nothing
end

end
