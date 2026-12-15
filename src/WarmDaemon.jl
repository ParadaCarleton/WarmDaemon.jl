"""
A warm Julia daemon per repository. It keeps packages loaded and compiled, applies edits with Revise, and runs
scripts and test suites that the `warmd` client sends over a Unix socket. DaemonMode hosts the socket, the
per-request module, the output and the exit code; this package adds the Revise gate, the test runner, memory release and the collector governor.
"""
module WarmDaemon

using DaemonMode: DaemonMode
using Logging: ConsoleLogger, with_logger
using Pkg: Pkg
using Random: Random
using Revise: Revise
using TOML: TOML
using Test: Test, DefaultTestSet, TestSetException

public serve, process_cpu_seconds, run_tree

include("settings.jl")
include("system.jl")
include("governor.jl")
include("runner.jl")
include("gate.jl")
include("request.jl")
include("serve.jl")

function __init__()::Nothing
    JOURNAL[] = fdio(ccall(:dup, Cint, (Cint,), 2), true)
    push!(Base.include_callbacks, note_include)
    return nothing
end

end
