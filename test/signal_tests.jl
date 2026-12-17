# A child process, so that nothing but `using WarmDaemon` can have loaded `Profile`.
const SIGNAL_CHILD = """
using WarmDaemon
world = Base.get_world_counter()
println(stderr, "warmd-profile-ready")
readline()
println(stderr, "\\nwarmd-profile-world-delta: ", Base.get_world_counter() - world)
"""

@testset "a profile signal holds the world" begin
    # The first profile signal could load `Profile` and move the world age during a suite.
    if Sys.islinux() || Sys.isapple()
        errors = Pipe()
        command = `$(Base.julia_cmd()) --startup-file=no --threads=2,1 --project=$(Base.active_project()) -e $SIGNAL_CHILD`
        command = addenv(command, "JULIA_PROFILE_PEEK_HEAP_SNAPSHOT" => "false")
        child = open(pipeline(command; stderr = errors), "w")
        watchdog = Timer(_ -> kill(child, Base.SIGKILL), 300)
        try
            closewrite(errors)
            ready = "warmd-profile-ready\n"
            @test endswith(readuntil(errors, ready; keep = true), ready)
            profile_signal = Sys.isapple() ? "INFO" : "USR1"
            run(`kill -s $profile_signal $(getpid(child))`)
            report = readuntil(errors, "Total snapshots"; keep = true)
            @test endswith(report, "Total snapshots")
            println(child)
            @test occursin(r"(?m)^warmd-profile-world-delta: 0$", read(errors, String))
            @test success(child)
        finally
            close(watchdog)
            try
                kill(child, Base.SIGKILL)
                wait(child)
            finally
                close(child)
                close(errors)
            end
        end
    end
end
