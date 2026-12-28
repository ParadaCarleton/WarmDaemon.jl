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

"""The functions of Julia and Revise that read a file, or run code from a string that can."""
const FILE_READERS = Set([:include, :includet, Symbol("@includet"), :include_string, :evalfile, :parsefile, :open, :eachline,
                          :read, :read!, :readavailable, :readbytes!, :readchomp, :readdir, :readline, :readlines, :readuntil])

"""
    file_reader(code)

The first function in the parsed `code` that reads a file, called or passed on; `nothing` without one.
No map tells which items depend on a file that the startup code reads.
"""
file_reader(name::Symbol)::Union{Nothing, Symbol} = name in FILE_READERS ? name : nothing
file_reader(quoted::QuoteNode)::Union{Nothing, Symbol} = file_reader(quoted.value)
file_reader(call::Expr)::Union{Nothing, Symbol} = something(map(file_reader, call.args)..., Some(nothing))
file_reader(_)::Nothing = nothing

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
    reader = file_reader(Meta.parseall(get(table, "startup", "")))
    isnothing(reader) || error("warmd.toml: `startup` uses `$reader`, and test.skip_sources cannot tell which items need that file. ",
                              "Move the code into `startup` itself, a test setup or a package of the tree")
    return Skips.Paths(inside(table["test"]["dir"]), inside.(sources), "warmd.toml", inside(table["project"]))
end

"""Read the suite options for `package` in `tree`."""
function read_test_suite(table::AbstractDict{<:AbstractString}, tree::AbstractString, package::AbstractString)::Union{ItemSuite, ScriptSuite}
    test = table["test"]::Dict{String, Any}
    if test["mode"] == "testitems"
        floor = get(test, "cpu_use_floor", nothing)
        return ItemSuite(joinpath(package, test["dir"]), get(test, "test_suffixes", ["_test.jl", "_tests.jl"]),
                         get(test, "setup_suffixes", ["_testsetup.jl", "_testsetups.jl"]), isnothing(floor) ? nothing : Float64(floor), skip_paths(table, tree))
    end
    test["mode"] == "script" || error("warmd.toml: test mode $(repr(test["mode"])) is neither \"testitems\" nor \"script\"")
    return ScriptSuite(joinpath(package, test["entry"]))
end

"""Settings of the tree at `tree`. The `warmd` client checks every key and type before a daemon starts."""
function read_settings(tree::AbstractString)::Settings
    table = TOML.parsefile(joinpath(tree, "warmd.toml"))
    package = normpath(joinpath(tree, table["package"]))
    suite = read_test_suite(table, tree, package)
    name = TOML.parsefile(joinpath(package, "Project.toml"))["name"]::String
    return Settings(tree, package, name, [joinpath(package, env) for env in get(table, "preload", String[])],
                    get(table, "gpu_packages", String[]), get(table, "startup", ""), suite)
end

"""The settings of this daemon's tree. `load!` sets them, and `reread_test_settings!` updates the suite."""
const SETTINGS = Ref{Union{Nothing, Settings}}(nothing)

"""
Update the suite and preserve the daemon's startup settings.
Return the reason if the suite options are invalid.
"""
function reread_test_settings!(settings::Settings)::Union{Nothing, String}
    try
        table = TOML.parsefile(joinpath(settings.tree, "warmd.toml"))
        suite = read_test_suite(table, settings.tree, settings.package)
        SETTINGS[] = Settings(settings.tree, settings.package, settings.package_name, settings.preload,
                              settings.gpu_packages, settings.startup, suite)
    catch problem
        problem isa Union{TOML.ParserError, SystemError, Base.IOError, ErrorException} || rethrow()
        return sprint(showerror, problem)
    end
    return nothing
end
