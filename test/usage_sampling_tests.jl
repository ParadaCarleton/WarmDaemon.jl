module UsageSamplingTests

using Test
using WarmDaemon: Usage

@testset "sampling follows the platform default and the explicit setting" begin
    mktemp() do plain, script
        write(script, "1 + 1\n")
        flush(script)
        @test withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => nothing) == !Sys.isapple()
        @test withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "yes")
        @test !withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "no")
        @test_throws ArgumentError withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "off")
    end
end

@testset "the daemon finds a profiler in a script and in the files it includes" begin
    mktempdir() do directory
        """Write `text` to the fixture file `name` and return its path."""
        function source(name::AbstractString, text::AbstractString)::String
            path = joinpath(directory, name)
            write(path, text)
            return path
        end
        source("deep.jl", "using Profile: Profile\n")
        source("middle.jl", "include(\"deep.jl\")\ninclude(\"outer.jl\")\n")
        @test Usage.uses_profiler(source("outer.jl", "include(\"middle.jl\")\n"))
        # Regression: the scan missed a path that `joinpath` builds.
        joined = source("joined.jl", "include(joinpath(@__DIR__, \"..\", \"$(basename(directory))\", \"deep.jl\"))\n")
        @test Usage.uses_profiler(joined)
        @test !withenv(() -> Usage.samples_threads(joined), "WARMD_SAMPLE" => "yes")
        # Regression: the scan read a string in the comment after the call as part of the path.
        @test Usage.uses_profiler(source("commented.jl", "include(\"deep.jl\") # \"load helpers\"\n"))
        @test Usage.uses_profiler(source("called.jl", "f() = Profile.@profile 1 + 1\n"))
        @test !Usage.uses_profiler(source("remark.jl", "# Profile this later\n1 + 1\n"))
        @test !Usage.uses_profiler(source("broken.jl", "f(\n"))
        @test !Usage.uses_profiler(source("plain.jl", "include(\"missing.jl\")\ninclude(joinpath(\"a\", \"b.jl\"))\nProfiles = 1\n"))
    end
end

end
