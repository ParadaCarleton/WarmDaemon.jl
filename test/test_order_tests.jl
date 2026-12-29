@testset "TestOrder sorts longest first and puts unrecorded items first" begin
    empty!(W.TestOrder.DURATIONS)
    merge!(W.TestOrder.DURATIONS, Dict("short" => 0.1, "long" => 9.0, "mid" => 1.0))
    items = ["short", "new", "long", "mid"]
    @test W.TestOrder.longest_first!(items, identity) === items
    @test items == ["new", "long", "mid", "short"]
    reverse!(items)
    @test W.TestOrder.longest_first!(items, String) == ["new", "long", "mid", "short"]
end

@testset "TestOrder keeps durations in a file between runs" begin
    path = joinpath(mktempdir(), "durations.toml")
    old_path, old_durations = W.TestOrder.PATH[], copy(W.TestOrder.DURATIONS)
    try
        empty!(W.TestOrder.DURATIONS)
        @test W.TestOrder.load!(path) == 0  # no file yet
        W.TestOrder.record!("a \"quoted\" name", 2.5)
        W.TestOrder.record!("plain", 0.25)
        W.TestOrder.save()
        @test !isfile(path * ".partial")
        empty!(W.TestOrder.DURATIONS)  # a new daemon
        @test W.TestOrder.load!(path) == 2
        @test W.TestOrder.DURATIONS == Dict("a \"quoted\" name" => 2.5, "plain" => 0.25)
        # A recording of this run wins over the file.
        W.TestOrder.record!("plain", 1.0)
        @test W.TestOrder.load!(path) == 0
        @test W.TestOrder.DURATIONS["plain"] == 1.0
    finally
        W.TestOrder.PATH[] = old_path
        empty!(W.TestOrder.DURATIONS)
        merge!(W.TestOrder.DURATIONS, old_durations)
    end
end

@testset "TestOrder ignores an unreadable or malformed file" begin
    path = joinpath(mktempdir(), "durations.toml")
    old_path, old_durations = W.TestOrder.PATH[], copy(W.TestOrder.DURATIONS)
    try
        empty!(W.TestOrder.DURATIONS)
        write(path, "this is = = not toml\n")
        @test (@test_logs (:warn, r"unreadable") W.TestOrder.load!(path)) == 0
        write(path, "good = 3.0\nnegative = -1.0\ntext = \"x\"\nnotnumber = nan\n")
        @test W.TestOrder.load!(path) == 1
        @test W.TestOrder.DURATIONS == Dict("good" => 3.0)
        W.TestOrder.save()  # a run replaces the file
        @test W.TestOrder.TOML.parsefile(path) == Dict("good" => 3.0)
    finally
        W.TestOrder.PATH[] = old_path
        empty!(W.TestOrder.DURATIONS)
        merge!(W.TestOrder.DURATIONS, old_durations)
    end
end

@testset "TestOrder saves nothing without a path" begin
    old_path = W.TestOrder.PATH[]
    try
        W.TestOrder.PATH[] = nothing
        @test W.TestOrder.save() === nothing
    finally
        W.TestOrder.PATH[] = old_path
    end
end

@testset "a durations write failure preserves the existing destination and in-memory order" begin
    mktempdir() do directory
        path = mkpath(joinpath(directory, "durations.toml"))
        marker = joinpath(path, "keep")
        write(marker, "original")
        previous_path = W.TestOrder.PATH[]
        try
            W.TestOrder.load!(path)
            @test (@test_logs (:warn, r"could not save a file of the test runner") W.TestOrder.save()) === nothing
            @test read(marker, String) == "original"
            @test readdir(directory) == ["durations.toml"]
        finally
            W.TestOrder.PATH[] = previous_path
        end
    end
end
