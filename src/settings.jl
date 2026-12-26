"""A suite of ReTestItems `@testitem`s, run by `run_suite` with one persistent module per item."""
struct ItemSuite
    dir::String
    test_suffixes::Vector{String}
    setup_suffixes::Vector{String}
    cpu_use_floor::Union{Nothing, Float64}
    gpu_workers::Int
end

"""A suite that one script runs, such as `test/runtests.jl` with plain `@testset`s, in a fresh module per run."""
struct ScriptSuite
    entry::String
end

"""A repository's daemon settings, from the `warmd.toml` at the root of its tree; every path is absolute."""
struct Settings
    tree::String
    package::String
    package_name::String
    preload::Vector{String}
    gpu_packages::Vector{String}
    startup::String
    suite::Union{ItemSuite, ScriptSuite}
end

"""Require a positive integer count of GPU workers."""
function check_gpu_workers(workers::Any)::Nothing
    workers isa Integer && !(workers isa Bool) && workers >= 1 ||
        throw(ArgumentError("test.gpu_workers must be a positive integer"))
    return nothing
end

"""Settings of the tree at `tree`. The `warmd` client checks every key and type before a daemon starts."""
function read_settings(tree::AbstractString)::Settings
    table = TOML.parsefile(joinpath(tree, "warmd.toml"))
    package = normpath(joinpath(tree, table["package"]))
    test = table["test"]::Dict{String, Any}
    suite = if test["mode"] == "testitems"
        floor = get(test, "cpu_use_floor", nothing)
        gpu_workers = get(test, "gpu_workers", 1)
        check_gpu_workers(gpu_workers)
        ItemSuite(joinpath(package, test["dir"]), get(test, "test_suffixes", ["_test.jl", "_tests.jl"]),
                  get(test, "setup_suffixes", ["_testsetup.jl", "_testsetups.jl"]), isnothing(floor) ? nothing : Float64(floor),
                  gpu_workers)
    else
        test["mode"] == "script" || error("warmd.toml: test mode $(repr(test["mode"])) is neither \"testitems\" nor \"script\"")
        ScriptSuite(joinpath(package, test["entry"]))
    end
    name = TOML.parsefile(joinpath(package, "Project.toml"))["name"]::String
    return Settings(tree, package, name, [joinpath(package, env) for env in get(table, "preload", String[])],
                    get(table, "gpu_packages", String[]), get(table, "startup", ""), suite)
end

"""The settings of this daemon's tree; `load!` sets them."""
const SETTINGS = Ref{Union{Nothing, Settings}}(nothing)
