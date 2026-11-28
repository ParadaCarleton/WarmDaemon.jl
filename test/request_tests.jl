using DaemonMode: DaemonMode
using Supposition: Data, @check

@testset "a request parses into its kind, environment, script and arguments" begin
    request = W.parse_request(["warmd-1", "run", "2", "A=1", "B=x=y", "s.jl", "a", ""])
    @test request.kind === :run
    @test request.environment == Dict("A" => "1", "B" => "x=y")
    @test (request.script, request.args) == ("s.jl", ["a", ""])
    @test W.parse_request(["warmd-1", "test", "0", "", "a_tests.jl"]).args == ["a_tests.jl"]
    @test_throws "another protocol" W.parse_request(["warmd-0", "run", "0", "s.jl"])
    @test_throws "unknown request kind" W.parse_request(["warmd-1", "exec", "0", "s.jl"])
    @test_throws "lacks '='" W.parse_request(["warmd-1", "run", "1", "A", "s.jl"])
end

@testset "any request survives its argument list" begin
    keys = Data.Text(Data.Characters(); min_len = 1, max_len = 8) |> Data.filter(key -> !occursin('=', key))
    texts = Data.Text(Data.Characters(); max_len = 8)
    @check max_examples = 300 function round_trip(environment = Data.Vectors(Data.Pairs(keys, texts); max_size = 4), script = texts, args = Data.Vectors(texts; max_size = 4))
        entries = Dict(environment)
        request = W.parse_request(["warmd-1", "run", string(length(entries)), ["$key=$value" for (key, value) in entries]..., script, args...])
        request.environment == entries && request.script == script && request.args == args
    end
end

@testset "a job's exit code" begin
    @test W.job_exit_code(Threads.@spawn 0) == 0
    @test W.job_exit_code(Threads.@spawn throw(DaemonMode.SystemExit(3))) == 3
    @test W.job_exit_code(Threads.@spawn throw(LoadError("s.jl", 1, DaemonMode.SystemExit(4)))) == 4
    path = tempname()
    code = open(io -> redirect_stderr(() -> W.job_exit_code(Threads.@spawn error("asked to fail")), io), path, "w")
    @test code == 1
    @test occursin("asked to fail", read(path, String))
end

@testset "the client's environment and arguments leave with the run" begin
    # `run_request` needs a client socket; this checks the restore that wraps every run.
    script_module = Module(:Script)
    Core.eval(script_module, :(ARGS = String[]))
    W.set_arguments!(script_module, ["a", "b"])
    @test getglobal(script_module, :ARGS) == ["a", "b"] && Base.ARGS == ["a", "b"]
    W.set_arguments!(script_module, String[])
    @test isempty(getglobal(script_module, :ARGS)) && isempty(Base.ARGS)
end
