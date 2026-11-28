@testset "a preload that throws becomes a start fault" begin
    # Regression: a failed preload only warned into the daemon log, so a run that needed the package failed unexplained.
    env = mktempdir()
    missing_id, skipped_id = Base.UUID(rand(UInt128)), Base.UUID(rand(UInt128))
    write(joinpath(env, "Project.toml"), "[deps]\nTest = \"8dfed614-e22c-5e08-85e1-65c5234f0b40\"\nNoSuchPackage = \"$missing_id\"\nSkippedPackage = \"$skipped_id\"\n")
    faults = @test_logs (:error, "preload failed") W.preload([env], ["SkippedPackage"])
    @test length(faults) == 1
    @test startswith(only(faults), "the daemon failed to preload NoSuchPackage, so a run that loads it pays the load or fails: ")
end
