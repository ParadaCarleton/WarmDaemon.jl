"""Load each package of the environments `envs` except the `skipped`; return a problem line for each load that threw."""
function preload(envs::Vector{String}, skipped::Vector{String})::Vector{String}
    problems = String[]
    for env in envs, (name, uuid) in TOML.parsefile(joinpath(env, "Project.toml"))["deps"]
        name in skipped && continue
        try
            Base.require(Base.PkgId(Base.UUID(uuid), name))
        catch problem
            @error "preload failed" name exception = (problem, catch_backtrace())
            push!(problems, "package $name failed to load: $(first(sprint(showerror, problem), 2000))")
        end
    end
    return problems
end

"""Fail the load unless `problems` is empty."""
function refuse_load(problems::Vector{String})::Nothing
    isempty(problems) && return nothing
    error("warmd cannot load the tree:\n" * join(problems, "\n"))
end

"""Take the exclusive lock on the open file `lock`; closing the file releases it."""
function flock_exclusive(lock::IOStream)::Nothing
    # 2 is LOCK_EX.
    ccall(:flock, Cint, (Cint, Cint), reinterpret(Cint, fd(lock)), Cint(2)) == 0 || error("flock failed: $(Libc.strerror())")
    return nothing
end

"""
Load the tree's package and the CPU packages from the preload environments.
Run the startup code in `Main`.
Fail if a package, an extension, or the startup code fails to load.
Return the loaded tree package.
"""
function load_tree!(settings::Settings)::Module
    package = Base.require(Base.PkgId(Base.UUID(TOML.parsefile(joinpath(settings.package, "Project.toml"))["uuid"]), settings.package_name))
    problems = preload(settings.preload, settings.gpu_packages)
    try
        include_string(Main, settings.startup, "warmd.toml startup")
    catch problem
        push!(problems, "the startup code failed: $(first(sprint(showerror, problem), 2000))")
    end
    settings.suite isa ItemSuite && make_skip_module!()
    refuse_load([problems; extension_problems()])
    return package
end

"""
    run_tree(tree)

Run the CPU test items under `tree` once in this Julia process.
Set `test.mode = "testitems"` and activate the tree's test environment before calling.
Provide at least one CPU item.
Run shared items in parallel and alone items in series.
Return whether the run passed.
Throw if the tree fails to load.

```julia
import WarmDaemon
WarmDaemon.run_tree(pwd())
```
"""
function run_tree(tree::AbstractString)::Bool
    settings = read_settings(abspath(tree))
    suite = settings.suite
    suite isa ItemSuite || error("run_tree needs `test.mode = \"testitems\"` in warmd.toml")
    previous_settings = SETTINGS[]
    previous_skip_module = SKIP_MODULE[]
    previous_load_path = copy(LOAD_PATH)
    forget_setups!()
    SETTINGS[] = settings
    try
        prepend!(LOAD_PATH, ["@"; settings.preload])
        package = load_tree!(settings)
        loaded_from = pkgdir(package)
        (!isnothing(loaded_from) && samefile(loaded_from, settings.package)) ||
            error("run_tree: $(settings.package_name) loaded from $(repr(loaded_from)); expected $(settings.package)")
        Base.identify_package(settings.package_name) == Base.PkgId(package) ||
            error("run_tree: $(settings.package_name) resolves to a different package in the active environment")
        (; test_files, setup_files) = suite_files(suite)
        outcome = run_suite(test_files; setup_files, settings.gpu_packages, gpu_items = false)
        failed = extension_problems()
        foreach(problem -> println(stderr, "warmd: the run fails: ", problem), failed)
        return outcome.passed && isempty(failed)
    finally
        forget_setups!()
        SETTINGS[] = previous_settings
        SKIP_MODULE[] = previous_skip_module
        empty!(LOAD_PATH)
        append!(LOAD_PATH, previous_load_path)
    end
end

"""
Install and precompile the tree's project, then load what the daemon keeps warm, under the sync lock (a client syncs the
tree only under it): the tree's package, the packages of the preload environments but the GPU packages, then the startup
code in `Main`. Revise loaded first, with this package, so it tracks them all; the run's Revise gate needs the tree's
package tracked. A GPU package loads at the first run that needs it, and the daemon keeps it.
"""
function load!()::Nothing
    lock = open(ENV["WARMD_SYNC_LOCK"], "a")
    flock_exclusive(lock)
    Pkg.instantiate(; workspace = true)
    record_environment!(ENV["WARMD_TREE"])
    # `Pkg.precompile()` with no names drops every package's error; the errors of named packages throw.
    Pkg.precompile(collect(keys(Pkg.project().dependencies)))
    settings = SETTINGS[] = read_settings(ENV["WARMD_TREE"])
    load_tree!(settings)
    # The lock kept the tree as the loads read it; the first gate compares each tracked file against these stamps.
    record_stamps!(settings.tree)
    close(lock)
    return nothing
end

"""
Load the tree for the daemon's first run, on a default thread, with Pkg's and the packages' output to the run's client.
A failed load ends the reply with exit code 79, then the daemon exits, so the next run meets a fresh daemon.
"""
function load_for_first_run()::Nothing
    started = time()
    loading = Threads.@spawn :default load!()
    try
        wait(loading)
    catch problem
        problem isa TaskFailedException || rethrow()
        Base.invokelatest(Base.display_error, stderr, Base.current_exceptions(loading))
        journal("warmd: the tree failed to load; exiting")
        println(stdout, DaemonMode.end_token(79))
        hard_exit(2)
    end
    journal("warmd loaded: hash $(ENV["WARMD_HASH"]) in $(round(time() - started; digits = 1)) s")
    return nothing
end

"""Publish the daemon's Julia build and launch status for the client."""
function write_status(path::AbstractString)::Nothing
    build_path = path * ".julia-build"
    open(build_path * ".partial", "w") do io
        println(io, getpid())
        println(io, VERSION, "+", Base.GIT_VERSION_INFO.commit_short)
    end
    mv(build_path * ".partial", build_path; force = true)
    status = Dict("hash" => ENV["WARMD_HASH"], "code_hash" => ENV["WARMD_CODE_HASH"], "pid" => getpid(),
                  "threads" => Threads.nthreads(), "image" => ENV["WARMD_IMAGE"])
    open(io -> TOML.print(io, status), path * ".partial", "w")
    mv(path * ".partial", path; force = true)
    return nothing
end

"""
Serve requests on the Unix socket until a client sends DaemonMode's end request, then exit 0. The tree loads at the first
run, inside the job that asked: hq owns every box's CPUs, so the daemon does no work while no client waits.
"""
function serve()::Union{}
    socket = ENV["WARMD_SOCKET"]
    write_status(ENV["WARMD_STATUS"])
    journal("warmd ready, unloaded: hash $(ENV["WARMD_HASH"]) pid $(getpid()) threads $(Threads.nthreads()) socket $socket image $(unsafe_string(Base.JLOptions().image_file))")
    # The gate revises on its own terms, so DaemonMode gets no reviser.
    DaemonMode.serve_sync(socket, false, DaemonMode.noreviser; print_stack = true)
    hard_exit(0)
end
