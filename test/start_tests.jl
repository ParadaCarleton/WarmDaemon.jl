@testset "a preload that throws is a load problem" begin
    # Regression: a failed preload only warned into the daemon log, so a run that needed the package failed unexplained.
    env = mktempdir()
    missing_id, skipped_id = Base.UUID(rand(UInt128)), Base.UUID(rand(UInt128))
    write(joinpath(env, "Project.toml"), "[deps]\nTest = \"8dfed614-e22c-5e08-85e1-65c5234f0b40\"\nNoSuchPackage = \"$missing_id\"\nSkippedPackage = \"$skipped_id\"\n")
    problems = @test_logs (:error, "preload failed") W.preload([env], ["SkippedPackage"])
    @test length(problems) == 1
    @test startswith(only(problems), "package NoSuchPackage failed to load: ")
end

@testset "a failed extension is a load problem, and a load problem fails the load" begin
    # Regression: an extension that failed to load at the start left a daemon that served without it.
    extension = Base.ExtensionId(Base.PkgId(Base.UUID(1), "FailedExt"), Base.PkgId(Test), 1, 0)
    @test isempty(W.extension_problems())
    @lock Base.require_lock push!(Base.EXT_DORMITORY_FAILED, extension)
    problems = try
        W.extension_problems()
    finally
        @lock Base.require_lock filter!(entry -> entry !== extension, Base.EXT_DORMITORY_FAILED)
    end
    @test problems == ["extension FailedExt of Test failed to load"]
    @test W.refuse_load(String[]) === nothing
    @test_throws "warmd cannot load the tree:\nfirst\nsecond" W.refuse_load(["first", "second"])
end

@testset "kill_children ends each child process" begin
    child = run(`sleep 60`; wait = false)
    W.kill_children()
    wait(child)
    @test child.termsignal == 9
end

@testset "a journal line carries the local time and reaches the log at once" begin
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    try
        W.journal("warmd loaded: ", 3)
    finally
        W.JOURNAL[] = saved
    end
    @test occursin(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d warmd loaded: 3\n$", String(take!(log)))
end

@testset "daemon status publishes its Julia build for the same process" begin
    path = joinpath(mktempdir(), "status")
    withenv("WARMD_HASH" => "config", "WARMD_CODE_HASH" => "code", "WARMD_IMAGE" => "none") do
        W.write_status(path)
    end
    @test W.TOML.parsefile(path)["pid"] == getpid()
    @test read(path * ".julia-build", String) == "$(getpid())\n$VERSION+$(Base.GIT_VERSION_INFO.commit_short)\n"
end
