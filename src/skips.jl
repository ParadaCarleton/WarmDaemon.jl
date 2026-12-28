"""
Skip the test items that a change cannot reach.
A map records the functions that each item's compiled code reaches.
A later run compares its tree with the map's tree and selects the items that the difference can reach.
A private Git repository beside the map holds the map's tree, since a job directory has no history.
It holds the contents of code files, and a digest in place of every other file.
"""
module Skips

using Fallout: Fallout
using TOML: TOML
using ..WarmDaemon: declared_extensions, package_preferences, package_sources, path_packages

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

"""The manifests of the environments on the load path."""
listed_manifests()::Vector{String} = String[manifest for manifest in Base.project_file_manifest_path.(filter(isfile, Base.load_path())) if !isnothing(manifest)]

"""
Each package that an environment on the load path lists, by name and UUID: its source, and its preferences as TOML.
Also each extension that a path package declares, with its triggers.
Julia takes a package from the first environment that lists it.
"""
function listed_packages()::Dict{String, Vector{String}}
    sources, extensions = Dict{Base.PkgId, String}(), Dict{Base.PkgId, Dict{String, String}}()
    for manifest in listed_manifests()
        mergewith!((earlier, _) -> earlier, sources, package_sources(manifest))
        mergewith!((earlier, _) -> earlier, extensions, declared_extensions(manifest))
    end
    preferences = package_preferences(keys(sources))
    written(id::Base.PkgId)::String = sprint((io, chosen) -> TOML.print(io, chosen; sorted = true), get(preferences, id, Dict{String, Any}()))
    packages = Dict("$(id.name) $(id.uuid)" => [source, written(id)] for (id, source) in sources)
    return merge!(packages, Dict(extension => [triggers] for declared in values(extensions) for (extension, triggers) in declared))
end

"""
The packages of `mapped` that `current` lacks or takes from another source or with other preferences, and the extensions
that it lacks or that load for other packages. A package that only `current` has reaches no mapped item: code that starts to use it is itself a change.
"""
changed_packages(mapped::AbstractDict, current::AbstractDict)::Vector{String} =
    sort!(unique!([first(split(package)) for (package, entry) in mapped if get(current, package, nothing) != entry]))

"""
The path packages of `mapped` with a file that differs from the one in `commit`, except the package that holds the folder `tests`.
The map covers that package alone, so any item can reach the others.
"""
function edited_packages(store::Store, tests::AbstractString, commit::AbstractString, mapped::AbstractDict)::Vector{String}
    edited = String[]
    for (id, folder) in mergewith!((earlier, _) -> earlier, Dict{Base.PkgId, String}(), path_packages.(listed_manifests())...)
        place = relpath(folder, realpath(store.tree))
        tested = place == "." || startswith(tests, "$place/")
        (tested || first(splitpath(place)) == ".." || !haskey(mapped, "$(id.name) $(id.uuid)")) && continue
        isempty(git(store, "--literal-pathspecs", "diff", "--cached", "--name-only", commit, "--", place)) || push!(edited, id.name)
    end
    return sort!(edited)
end

"""Identify the platform and the installed runner of the compiled bodies. The map covers calls across thread counts."""
map_producer(store::Store)::String = "$(Sys.MACHINE) $(store.code_hash)"

"""Keep the Git repository beside the lane's index."""
git_folder(store::Store)::String = joinpath(dirname(store.index), "digests.git")

"""
The attributes of the private repository.
Git must compare the bytes that Julia reads, even when the source repository uses clean filters.
The selector reads the contents of `.jl` and `.toml` files. Of any other file it asks only whether it changed, so a digest stands for it and keeps the bundle small.
"""
const ATTRIBUTES = """
* -text -ident filter=digest -working-tree-encoding !diff
*.jl -filter
*.toml -filter
"""

"""Make the private repository in `folder`, complete before it gets its name: the two lanes share it."""
function make_repository(folder::AbstractString)::Nothing
    mktempdir(dirname(folder)) do staging
        repository = joinpath(staging, "digests.git")
        run(addenv(`git init --quiet --bare $repository`, "GIT_WORK_TREE" => nothing))
        run(`git --git-dir=$repository config core.bare false`)
        run(`git --git-dir=$repository config filter.digest.clean "git hash-object --stdin"`)
        run(`git --git-dir=$repository config filter.digest.required true`)
        mkpath(joinpath(repository, "info"))
        # The daemon's tree also holds generated files. Only the listed ones count.
        write(joinpath(repository, "info", "exclude"), "*\n")
        write(joinpath(repository, "info", "attributes"), ATTRIBUTES)
        try
            Base.Filesystem.rename(repository, folder)
        catch problem
            problem isa Base.IOError && isdir(folder) || rethrow()
        end
    end
    return nothing
end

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
    isdir(git_folder(store)) || make_repository(git_folder(store))
    dropped = setdiff(split(git(store, "ls-files", "-z"), '\0'; keepempty = false), listed)
    git(store, "update-index", "--force-remove", "-z", "--stdin"; input = join(dropped, '\0'))
    git(store, "update-index", "--add", "-z", "--stdin"; input = join(listed, '\0'))
    return nothing
end

"""Commit the indexed tree with fixed author data, the map's producer as its subject and the listed packages as its body."""
function commit_tree!(store::Store)::String
    tree = chomp(git(store, "write-tree"))
    identity = [string("GIT_", role, "_", field) => text for role in ("AUTHOR", "COMMITTER")
                for (field, text) in ("NAME" => "warmd", "EMAIL" => "warmd@localhost", "DATE" => "2000-01-01T00:00:00Z")]
    message = "$(map_producer(store))\n\n" * sprint((io, packages) -> TOML.print(io, packages; sorted = true), listed_packages())
    return withenv(() -> String(chomp(git(store, "commit-tree", tree, "-F", "-"; input = message))), identity...)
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
    chomp(git(store, "show", "-s", "--format=%s", map.commit)) == map_producer(store) || return nothing
    covered = Set{String}(name for (name, entry) in map.testsets if entry.status == "ok")
    test_changes = split(git(store, "--literal-pathspecs", "diff", "--cached", "--name-only", "--no-renames", "-z",
                             map.commit, "--", map.layout.tests), '\0'; keepempty = false)
    fixtures = filter(file -> !endswith(file, ".jl") && !Fallout.dependency_file(file, map.sources, map.project), test_changes)
    mapped = TOML.parse(git(store, "show", "-s", "--format=%b", map.commit))
    packages = unique!(append!(changed_packages(mapped, listed_packages()), edited_packages(store, map.layout.tests, map.commit, mapped)))
    if !isempty(fixtures) || !isempty(packages)
        reason = isempty(packages) ? "a fixture in the tests directory changed: $(first(fixtures))" : "packages changed: $(join(packages, ", "))"
        return Selection([name => reason for name in sort!(collect(covered))], covered)
    end
    chosen = withenv(() -> Fallout.select_testsets(store.tree, map, map.commit, ""; dependency_files = false), git_variables(store)...)
    return Selection(chosen.reasons, covered)
end

"""Record the listed files and packages before a test run."""
function snapshot!(store::Store)::String
    external = index_tree!(store)
    isnothing(external) || error("warmd: $external points outside the tree; no map written")
    return commit_tree!(store)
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
    snapshot!(store) == commit || error("warmd: the test run changed the listed tree or its packages; no map written")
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
