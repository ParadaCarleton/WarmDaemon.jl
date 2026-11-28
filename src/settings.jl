"""A suite of ReTestItems `@testitem`s, run by `run_suite` with one persistent module per item."""
struct ItemSuite
    dir::String
    test_suffixes::Vector{String}
    setup_suffixes::Vector{String}
    gpu_env::Union{Nothing, String}
    cpu_use_floor::Union{Nothing, Float64}
end

"""A suite that one script runs, such as `test/runtests.jl` with plain `@testset`s, in a fresh module per run."""
struct ScriptSuite
    entry::String
    gpu_env::Union{Nothing, String}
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

"""Settings of the tree at `tree`. The `warmd` client checks every key and type before a daemon starts."""
function read_settings(tree::AbstractString)::Settings
    table = TOML.parsefile(joinpath(tree, "warmd.toml"))
    package = normpath(joinpath(tree, table["package"]))
    test = table["test"]::Dict{String, Any}
    gpu_env = get(test, "gpu_env", nothing)
    suite = if test["mode"] == "testitems"
        floor = get(test, "cpu_use_floor", nothing)
        ItemSuite(joinpath(package, test["dir"]), get(test, "test_suffixes", ["_test.jl", "_tests.jl"]),
                  get(test, "setup_suffixes", ["_testsetup.jl", "_testsetups.jl"]), gpu_env, isnothing(floor) ? nothing : Float64(floor))
    else
        test["mode"] == "script" || error("warmd.toml: test mode $(repr(test["mode"])) is neither \"testitems\" nor \"script\"")
        ScriptSuite(joinpath(package, test["entry"]), gpu_env)
    end
    name = TOML.parsefile(joinpath(package, "Project.toml"))["name"]::String
    return Settings(tree, package, name, [joinpath(package, env) for env in get(table, "preload", String[])],
                    get(table, "gpu_packages", String[]), get(table, "startup", ""), suite)
end

"""The settings of this daemon's tree; `load!` sets them."""
const SETTINGS = Ref{Settings}()
