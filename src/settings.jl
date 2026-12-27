"""A suite of ReTestItems `@testitem`s, run by `run_suite` with one persistent module per item."""
struct ItemSuite
    dir::String
    test_suffixes::Vector{String}
    setup_suffixes::Vector{String}
    cpu_use_floor::Union{Nothing, Float64}
    """What `Skips` maps; `nothing` runs every item."""
    skip_paths::Union{Nothing, Skips.Paths}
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

"""The paths, relative to the tree, that decide which items a run skips; `nothing` without `test.skip_sources`."""
function skip_paths(table::AbstractDict{<:AbstractString}, tree::AbstractString)::Union{Nothing, Skips.Paths}
    haskey(table["test"], "skip_sources") || return nothing
    package = table["package"]
    inside(path::AbstractString)::String = String(rstrip(normpath(package, path), '/'))
    sources = table["test"]["skip_sources"]
    isempty(sources) && error("warmd.toml: test.skip_sources needs at least one source directory")
    for source in sources
        path = inside(source)
        (isabspath(source) || isabspath(path) || first(splitpath(path)) == ".." || !isdir(joinpath(tree, path))) &&
            error("warmd.toml: test.skip_sources entry $(repr(source)) must name a directory inside the tree")
    end
    return Skips.Paths(inside(table["test"]["dir"]), inside.(sources), "warmd.toml", inside(table["project"]))
end

"""Settings of the tree at `tree`. The `warmd` client checks every key and type before a daemon starts."""
function read_settings(tree::AbstractString)::Settings
    table = TOML.parsefile(joinpath(tree, "warmd.toml"))
    package = normpath(joinpath(tree, table["package"]))
    test = table["test"]::Dict{String, Any}
    suite = if test["mode"] == "testitems"
        floor = get(test, "cpu_use_floor", nothing)
        ItemSuite(joinpath(package, test["dir"]), get(test, "test_suffixes", ["_test.jl", "_tests.jl"]),
                  get(test, "setup_suffixes", ["_testsetup.jl", "_testsetups.jl"]), isnothing(floor) ? nothing : Float64(floor), skip_paths(table, tree))
    else
        test["mode"] == "script" || error("warmd.toml: test mode $(repr(test["mode"])) is neither \"testitems\" nor \"script\"")
        ScriptSuite(joinpath(package, test["entry"]))
    end
    name = TOML.parsefile(joinpath(package, "Project.toml"))["name"]::String
    return Settings(tree, package, name, [joinpath(package, env) for env in get(table, "preload", String[])],
                    get(table, "gpu_packages", String[]), get(table, "startup", ""), suite)
end

"""The settings of this daemon's tree. `load!` sets them, and `reread_settings!` before each later run."""
const SETTINGS = Ref{Union{Nothing, Settings}}(nothing)

"""
Read the settings of the tree at `tree` again, and return the problem of a wrong one.
Only the options of `test` can differ from the loaded settings: the client restarts the daemon for any other change.
"""
function reread_settings!(tree::AbstractString)::Union{Nothing, String}
    try
        SETTINGS[] = read_settings(tree)
    catch problem
        problem isa ErrorException || rethrow()
        return problem.msg
    end
    return nothing
end
