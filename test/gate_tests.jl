"""Write the package `name` under `tree` with `answer() = 1`, load it, and return its source file and module."""
function load_gate_package(tree::String, name::String, contents::String = "module $name\nanswer() = 1\nend\n")::Tuple{String, Module}
    mkpath(joinpath(tree, name, "src"))
    write(joinpath(tree, name, "Project.toml"), "name = \"$name\"\nuuid = \"$(Base.UUID(rand(UInt128)))\"\nversion = \"0.1.0\"\n")
    source = joinpath(tree, name, "src", "$name.jl")
    write(source, contents)
    tree in LOAD_PATH || push!(LOAD_PATH, tree)
    return source, Base.require(Main, Symbol(name))
end

"""Replace `path` as rsync does: write a new file beside it, then rename it over the old one."""
function replace_file(path::String, text::String)::Nothing
    write(path * ".new", text)
    mv(path * ".new", path; force = true)
    return nothing
end

@testset "a file stamp changes when a sync replaces the file" begin
    path = joinpath(mktempdir(), "file.jl")
    write(path, "answer() = 1\n")
    before = W.file_stamp(path)
    replace_file(path, "answer() = 2\n")
    @test W.file_stamp(path) != before
    @test W.file_stamp(path * ".missing") == (0, 0.0, 0)
end

@testset "source binding snapshots ignore function edits and preserve module names" begin
    path = joinpath(mktempdir(), "bindings.jl")
    text(number, answer) = "module Outer\nmodule Inner\nconst WIDTH = $number\nanswer() = $answer\nend\nend\n"
    write(path, text(32, 1))
    baseline = W.source_bindings(path)
    write(path, text(32, 2))
    @test W.source_bindings(path) == baseline
    write(path, text(64, 2))
    @test W.source_bindings(path) != baseline
    write(path, replace(text(32, 1), "module Inner" => "module Other"))
    @test W.source_bindings(path) != baseline
end

@testset "the gate applies an edit that Revise's file watcher has not queued" begin
    # Regression: the gate slept 0.5 s and hoped the watcher had queued the sync's edits by then.
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateEdit")
    W.record_stamps!(tree)
    # The watcher queues under Revise's lock, so holding it leaves the edit to the gate alone.
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateEdit\nanswer() = 2\nend\n")
        W.revise_gate(tree)
    end
    @test restart === nothing
    @test Base.invokelatest(gate_module.answer) == 2
    @test W.stamp_and_queue!(tree) == 0
end

@testset "the gate's stamps come before Revise reads, so a later replacement queues at the next gate" begin
    # A stamp taken after the read would record a replacement that lands between them, and its edit would never apply.
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateOrder")
    W.record_stamps!(tree)
    stamped = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateOrder\nanswer() = 2\nend\n")
        W.stamp_and_queue!(tree)
    end
    @test stamped == 1 && W.READ_STAMPS[source] == W.file_stamp(source)
    replace_file(source, "module GateOrder\nanswer() = 3\nend\n")
    @test W.stamp_and_queue!(tree) == 1
    W.Revise.revise(; throw = true)
end

@testset "the gate's log records go to the journal, so the reply starts with warmd's mark" begin
    # Regression: Revise's warning for a dropped include reached the client before WARMD-REVISE, so the client failed.
    tree = mktempdir()
    mkpath(joinpath(tree, "GateDrop", "src"))
    write(joinpath(tree, "GateDrop", "Project.toml"), "name = \"GateDrop\"\nuuid = \"$(Base.UUID(rand(UInt128)))\"\nversion = \"0.1.0\"\n")
    source = joinpath(tree, "GateDrop", "src", "GateDrop.jl")
    write(joinpath(tree, "GateDrop", "src", "extra.jl"), "extra() = 1\n")
    write(source, "module GateDrop\ninclude(\"extra.jl\")\nend\n")
    tree in LOAD_PATH || push!(LOAD_PATH, tree)
    Base.require(Main, :GateDrop)
    W.record_stamps!(tree)
    journal, saved = IOBuffer(), W.JOURNAL[]
    W.JOURNAL[] = journal
    restart = try
        @test_logs @lock W.Revise.revise_lock begin
            replace_file(source, "module GateDrop\nend\n")
            W.revise_gate(tree)
        end
    finally
        W.JOURNAL[] = saved
    end
    @test startswith(restart, "Source files left the package")
    @test occursin("no longer `include`d", String(take!(journal)))
end

@testset "the gate revises a package that loaded after its stamps were recorded" begin
    # A run may load a tree package the start did not; its files have no stamp until the next gate.
    tree = mktempdir()
    load_gate_package(tree, "GateKnown")
    W.record_stamps!(tree)
    source, late_module = load_gate_package(tree, "GateLate")
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateLate\nanswer() = 3\nend\n")
        W.revise_gate(tree)
    end
    @test restart === nothing
    @test Base.invokelatest(late_module.answer) == 3
end

@testset "the gate restarts when Revise rebinds a type alias" begin
    # Regression: a changed `NamedTuple` alias left methods with the old type, and every call threw a MethodError.
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateAlias")
    text(fields) = "module GateAlias\nconst Readings{T} = NamedTuple{$fields, Tuple{T, T}}\nread(x::Readings) = x.a\nanswer() = 1\nend\n"
    replace_file(source, text("(:a, :b)"))
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock W.revise_gate(tree)
    unchanged = @lock W.Revise.revise_lock begin
        replace_file(source, replace(text("(:a, :b)"), "answer() = 1" => "answer() = 2"))
        W.revise_gate(tree)
    end
    @test unchanged === nothing
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, text("(:a, :c)"))
        W.revise_gate(tree)
    end
    @test startswith(restart, "Revise changed a top-level binding") && occursin("GateAlias.jl", restart)
end

@testset "the gate restarts for changed global bindings" begin
    tree = mktempdir()
    text(number, global_number) = "module GateBindings\nconst WIDTH = $number\nconst BLOCKS = WIDTH * 2\nglobal count = $global_number\nanswer() = WIDTH\nend\n"
    source, _ = load_gate_package(tree, "GateBindings", text(32, 1))
    W.record_stamps!(tree)
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, text(64, 1))
        W.revise_gate(tree)
    end
    @test startswith(restart, "Revise changed a top-level binding")
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, text(64, 2))
        W.revise_gate(tree)
    end
    @test startswith(restart, "Revise changed a top-level binding")
end

@testset "a device probe's problem restarts the daemon before the Revise gate runs" begin
    # Regression: a daemon whose CUDA context held a sticky error (code 999) failed the next job at its first CUDA call.
    tree = mktempdir()  # no package, so the Revise gate's own reason marks a run that reached it
    gate_reason = W.revise_gate(tree)
    @test startswith(gate_reason, "Revise tracks no package file")
    @test W.restart_reason(tree, Function[() -> nothing, () -> "context broken"]) == "context broken"
    @test W.restart_reason(tree, Function[() -> nothing]) == gate_reason
    @test W.restart_reason(tree, Function[]) == gate_reason
    thrown = W.restart_reason(tree, Function[() -> error("probe exploded")])
    @test startswith(thrown, "A device probe threw:\n") && occursin("probe exploded", thrown)
    # A probe must answer a reason or `nothing`; any other answer is a broken probe, reported as such.
    @test startswith(W.restart_reason(tree, Function[() -> 1]), "A device probe threw:\nTypeError")
    # Without CUDACore loaded, the core registers no probe.
    @test isempty(W.DEVICE_PROBES)
end
