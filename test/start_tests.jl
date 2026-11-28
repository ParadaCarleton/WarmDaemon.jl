@testset "a preload that throws is a start problem" begin
    # Regression: a failed preload only warned into the daemon log, so a run that needed the package failed unexplained.
    env = mktempdir()
    missing_id, skipped_id = Base.UUID(rand(UInt128)), Base.UUID(rand(UInt128))
    write(joinpath(env, "Project.toml"), "[deps]\nTest = \"8dfed614-e22c-5e08-85e1-65c5234f0b40\"\nNoSuchPackage = \"$missing_id\"\nSkippedPackage = \"$skipped_id\"\n")
    problems = @test_logs (:error, "preload failed") W.preload([env], ["SkippedPackage"])
    @test length(problems) == 1
    @test startswith(only(problems), "package NoSuchPackage failed to load: ")
end

@testset "a failed extension is a start problem, and a start problem fails the start" begin
    # Regression: an extension that failed to load at the start left a daemon that served without it.
    extension = Base.ExtensionId(Base.PkgId(Base.UUID(1), "FailedExt"), Base.PkgId(Test), 1, 0)
    @test isempty(W.extension_problems())
    @lock Base.require_lock push!(Base.EXT_DORMITORY_FAILED, extension)
    problems = try
        W.extension_problems()
    finally
        @lock Base.require_lock filter!(entry -> entry !== extension, Base.EXT_DORMITORY_FAILED)
    end
    @test problems == ["extension FailedExt of Test failed to load; the daemon log has the error"]
    file = tempname()
    @test W.refuse_start(String[], file) === nothing
    @test !ispath(file)
    @test_throws "the daemon does not serve:\nfirst\nsecond" W.refuse_start(["first", "second"], file)
    @test read(file, String) == "first\nsecond"
end
