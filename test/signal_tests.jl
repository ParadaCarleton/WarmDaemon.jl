# A child process, so that nothing but `using WarmDaemon` can have loaded `Profile`.
const SIGNAL_CHILD = """
using WarmDaemon
world = Base.get_world_counter()
println("loaded")
readline()
println(Base.get_world_counter() - world)
"""

@testset "a profile signal holds the world" begin
    # Regression: the first SIGUSR1 loaded `Profile`, which moved the world age, and `run_suite` failed a passing run.
    if Sys.islinux()
        errors = Pipe()
        command = `$(Base.julia_cmd()) --startup-file=no --threads=2,1 --project=$(Base.active_project()) -e $SIGNAL_CHILD`
        child = open(pipeline(command; stderr = errors), "r+")
        close(errors.in)
        watchdog = Timer(_ -> kill(child, Base.SIGKILL), 300)
        @test readline(child) == "loaded"
        kill(child, 10)  # SIGUSR1
        report = readuntil(errors, "Total snapshots"; keep = true)
        @test endswith(report, "Total snapshots")
        println(child)
        @test readline(child) == "0"
        close(watchdog)
        close(child)
    end
end
