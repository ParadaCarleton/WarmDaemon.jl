"""
Skip the test items that a change cannot reach.
A map records the functions that each item's compiled code reaches.
A later run compares its tree with the map's tree and selects the items that the difference can reach.
A private Git repository beside the map holds the map's tree, since a job directory has no history.
"""
module Skips

using Fallout: Fallout

public Store, Paths, select, snapshot!, write_map

"""
Store the paths for map selection and Git indexing.
Both lanes read maps from the same folder.
"""
struct Store
    folder::String
    tree::String
    listing::String
    index::String
    code_hash::String
end

"""The paths of the suite, relative to the tree: the tests, the sources that the map covers, the settings file and the test project."""
struct Paths
    tests::String
    sources::Vector{String}
    settings::String
    project::String
end

"""An item that ran or failed to prepare. A preparation failure has no body."""
const Outcome = @NamedTuple{name::String, body::Union{Nothing, Function}, seconds::Float64, passed::Bool}

"""The selector's reasons and the names with coverage that permits skipping."""
struct Selection
    reasons::Vector{Pair{String, String}}
    covered::Set{String}
end

"""The name of the map file."""
const MAP = "map.toml"

"""
The Git bundle in `folder` that holds the tree of a map's `commit`. Each map names its own
bundle, so an old map and a new one can stand in one folder while it is refreshed.
"""
bundle_path(folder::AbstractString, commit::AbstractString)::String = joinpath(folder, string(commit, ".bundle"))

"""The folder in `folder` that holds the map of the running Julia: another build can compile other code."""
map_folder(folder::AbstractString)::String = joinpath(folder, Base.GIT_VERSION_INFO.commit_short)

"""
The files that decide what Julia loads and which preferences packages read: each project on the load path and above it in
its workspace, with its manifest and the local preferences beside it.
"""
function environment_inputs()::Vector{String}
    inputs = String[]
    for environment in Base.load_path()
        project = isfile(environment) ? environment : nothing
        while !isnothing(project)
            manifest = Base.project_file_manifest_path(project)
            append!(inputs, filter(isfile, [project; something(manifest, String[]); joinpath.(dirname(project), collect(Base.preferences_names))]))
            project = Base.base_project(project)
        end
    end
    return unique!(inputs)
end

"""
Identify the platform, installed runner and project environment of the compiled bodies.
The map covers calls across thread counts.
"""
function map_environment(store::Store, sources::AbstractVector{<:AbstractString}, project::AbstractString)::String
    inputs = environment_inputs()
    hashes = isempty(inputs) ? "" : replace(chomp(git(store, "hash-object", "--no-filters", "--", inputs...)), '\n' => ' ')
    return join((Sys.MACHINE, store.code_hash, Fallout.environment_digest(store.tree, sources, project), hashes), ' ')
end

"""Keep the Git repository beside the lane's index."""
git_folder(store::Store)::String = joinpath(dirname(store.index), "tree.git")

"""The variables that point Git at the private repository, for this process and its children."""
git_variables(store::Store)::Vector{Pair{String, String}} =
    ["GIT_DIR" => git_folder(store), "GIT_WORK_TREE" => store.tree, "GIT_INDEX_FILE" => store.index]

"""Run Git on the private repository and return its output; `input` goes to its standard input."""
function git(store::Store, arguments::AbstractString...; input::AbstractString = "")::String
    command = addenv(Cmd(`git $(collect(arguments))`; dir = store.tree), git_variables(store)...)
    return read(pipeline(command; stdin = IOBuffer(input)), String)
end

"""
Make the index hold the listed files of the tree as they are now.
Return the first link to a file outside the tree, if present, and leave the index alone.
Git reads only the files whose times changed since the last call.
"""
function index_tree!(store::Store)::Union{Nothing, String}
    listed = String[]
    tree = realpath(store.tree)
    for path in readlines(store.listing)
        input = joinpath(tree, path)
        if islink(input)
            if ispath(input) && first(splitpath(relpath(realpath(input), tree))) == ".."
                return path
            end
            push!(listed, path)
        elseif isfile(input)
            push!(listed, path)
        end
    end
    repository = git_folder(store)
    if !isdir(repository)
        git(store, "init", "--quiet")
        # The daemon's tree also holds generated files. Only the listed ones count.
        write(joinpath(repository, "info", "exclude"), "*\n")
    end
    attributes = joinpath(repository, "info", "attributes")
    # Git must compare the bytes Julia reads, even when the source repository uses clean filters.
    isfile(attributes) || write(attributes, "* -text -ident -filter -working-tree-encoding !diff\n")
    dropped = setdiff(split(git(store, "ls-files", "-z"), '\0'; keepempty = false), listed)
    git(store, "update-index", "--force-remove", "-z", "--stdin"; input = join(dropped, '\0'))
    git(store, "update-index", "--add", "-z", "--stdin"; input = join(listed, '\0'))
    return nothing
end

"""Commit the indexed tree with fixed author data and the environment as its subject."""
function commit_tree!(store::Store, environment::AbstractString)::String
    tree = chomp(git(store, "write-tree"))
    identity = [string("GIT_", role, "_", field) => text for role in ("AUTHOR", "COMMITTER")
                for (field, text) in ("NAME" => "warmd", "EMAIL" => "warmd@localhost", "DATE" => "2000-01-01T00:00:00Z")]
    return withenv(() -> String(chomp(git(store, "commit-tree", tree, "-m", environment))), identity...)
end

"""Read the map at `path` and import its tree into the private repository."""
function installed_map(store::Store, path::AbstractString)::Fallout.CoverageMap
    map = Fallout.read_map(path)
    known = success(pipeline(addenv(`git cat-file -e $(map.commit)`, git_variables(store)...); stderr = devnull))
    if !known
        bundle = bundle_path(map_folder(store.folder), map.commit)
        git(store, "fetch", "--quiet", bundle, "+refs/heads/map:refs/warmd/imported-map")
        imported = chomp(git(store, "rev-parse", "refs/warmd/imported-map"))
        imported == map.commit || error("warmd: $path and $bundle name different trees")
    end
    return map
end

"""Select the items that the tree's changes since the map can reach; `nothing` when this box has no map."""
function select(store::Store)::Union{Nothing, Selection}
    path = joinpath(map_folder(store.folder), MAP)
    isfile(path) || return nothing
    external = index_tree!(store)
    if !isnothing(external)
        println("WARMD-SKIPS unsafe map input: $external points outside the tree")
        return nothing
    end
    map = installed_map(store, path)
    environment = map_environment(store, map.sources, map.project)
    chomp(git(store, "show", "-s", "--format=%s", map.commit)) == environment || return nothing
    covered = Set{String}(name for (name, entry) in map.testsets if entry.status == "ok")
    test_changes = split(git(store, "--literal-pathspecs", "diff", "--cached", "--name-only", "--no-renames", "-z",
                             map.commit, "--", map.layout.tests), '\0'; keepempty = false)
    fixture = findfirst(file -> !endswith(file, ".jl"), test_changes)
    if !isnothing(fixture)
        reason = "a fixture in the tests directory changed: $(test_changes[fixture])"
        return Selection([name => reason for name in sort!(collect(covered))], covered)
    end
    chosen = withenv(() -> Fallout.select_testsets(store.tree, map, map.commit, ""), git_variables(store)...)
    return Selection(chosen.reasons, covered)
end

"""Record the listed files and project environment before a test run."""
function snapshot!(store::Store, paths::Paths)::String
    external = index_tree!(store)
    isnothing(external) || error("warmd: $external points outside the tree; no map written")
    environment = map_environment(store, paths.sources, paths.project)
    return commit_tree!(store, environment)
end

"""Build the map and bundle in a temporary directory. Publish the complete map after its bundle."""
function publish_map(build::Build, folder::AbstractString, commit::AbstractString)::Nothing where {Build}
    destination = abspath(folder)
    mkpath(destination)
    mktempdir(destination) do staging
        build(staging)
        Base.Filesystem.rename(bundle_path(staging, commit), bundle_path(destination, commit))
        Base.Filesystem.rename(joinpath(staging, MAP), joinpath(destination, MAP))
    end
    return nothing
end

"""
Write the map of a whole run into the running Julia's folder in `folder`. The run started from `commit` at world age `world`.
Include a bundle with the map's tree.
Keep items without passing coverage eligible for later runs.
"""
function write_map(store::Store, folder::AbstractString, paths::Paths, package::Module, setups::AbstractVector{Module}, outcomes::AbstractVector{Outcome}, commit::AbstractString, world::UInt)::Nothing
    snapshot!(store, paths) == commit || error("warmd: the test run changed the listed tree or project environment; no map written")
    git(store, "update-ref", "refs/heads/map", commit)
    passed = filter(outcome -> outcome.passed && !isnothing(outcome.body), outcomes)
    publish_map(map_folder(folder), commit) do staging
        git(store, "bundle", "create", "--quiet", bundle_path(staging, commit), "refs/heads/map")
        withenv(git_variables(store)...) do
            Fallout.CompiledMap.build(
                store.tree, joinpath(staging, MAP), Dict{String, Function}(outcome.name => outcome.body for outcome in passed);
                package, setups, milliseconds = Dict(outcome.name => round(Int, 1000 * outcome.seconds) for outcome in passed), world,
                paths.tests, paths.sources, runner = paths.settings, paths.project, commit,
            )
        end
    end
    return nothing
end

end
