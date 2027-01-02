"""
Skip the test items that no change since their last pass can reach.
Each run of test items leaves a record: the items that passed and failed, its tree, and a map of the functions that each passed item's compiled code reaches.
A later run compares its tree with the trees of the closest records and selects the items that the differences can reach.
A private Git repository holds the trees, since a job directory has no history.
It holds the contents of regular `.jl` and `.toml` files.
It holds a digest for other regular files.
It holds the target path of each symbolic link.
"""
module Skips

using Fallout: Fallout
using TOML: TOML
using ..WarmDaemon: declared_extensions, package_preferences, package_sources, path_packages

public Store, Paths, prune!, record!, select, snapshot!

"""
Store the paths for selection and Git indexing.
Both lanes read and write records in the same folder.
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

"""An item that ran or failed to prepare. A preparation failure has no body. `lacked_gpu` marks a GPU item whose job held no GPU."""
const Outcome = @NamedTuple{name::String, body::Union{Nothing, Function}, seconds::Float64, passed::Bool, lacked_gpu::Bool}

"""The selector's reasons and the names with coverage that permits skipping."""
struct Selection
    reasons::Vector{Pair{String, String}}
    covered::Set{String}
end

"""A record's files: its summary, Fallout's map of its passed items, and a Git bundle of its tree for the boxes and lanes that lack it."""
const FILES = (; summary = "record.toml", map = "map.toml", tree = "tree.bundle")

"""
A record's summary. `written` is its Unix time, and `producer` names the platform and the runner (`map_producer`).
`passed_without_gpu` holds the GPU items that passed in a job without a GPU, and `passed` holds the other passes.
"""
struct Record
    folder::String
    commit::String
    producer::String
    written::Float64
    passed::Set{String}
    passed_without_gpu::Set{String}
    failed::Set{String}
end

"""The folder in `folder` that holds the records of the running Julia: another build can compile other code."""
records_folder(folder::AbstractString)::String = joinpath(folder, Base.GIT_VERSION_INFO.commit_short)

"""The record in `folder`; `nothing` if the other lane deletes it meanwhile. A list that another runner's record lacks is empty."""
function read_record(folder::AbstractString)::Union{Nothing, Record}
    summary = try
        TOML.parse(read(joinpath(folder, FILES.summary), String))
    catch problem
        problem isa SystemError || rethrow()
        return nothing
    end
    names(list::String)::Set{String} = Set{String}(get(summary, list, String[]))
    return Record(folder, summary["commit"], summary["producer"], summary["written"], names("passed"), names("passed_without_gpu"), names("failed"))
end

"""The passes of `record` that count for a run that holds a GPU, or for one that holds none."""
passes(record::Record, gpu::Bool)::Set{String} = gpu ? record.passed : union(record.passed, record.passed_without_gpu)

"""The records of `store`, the newest first. A folder without a summary is none."""
function records(store::Store)::Vector{Record}
    folder = records_folder(store.folder)
    isdir(folder) || return Record[]
    found = filter!(!isnothing, [read_record(path) for path in readdir(folder; join = true) if isfile(joinpath(path, FILES.summary))])
    return sort!(convert(Vector{Record}, found); by = record -> record.written, rev = true)
end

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
Set the attributes of the private repository.
Keep the bytes of regular `.jl` and `.toml` files.
Use digests to compare the contents of other regular files.
"""
const ATTRIBUTES = """
* -text -ident filter=warmd-digest -working-tree-encoding !diff
*.jl -filter
*.toml -filter
"""

"""Publish the lane's private Git repository in `folder` after its files are complete."""
function make_repository(folder::AbstractString)::Nothing
    mktempdir(dirname(folder)) do staging
        repository = joinpath(staging, "digests.git")
        run(addenv(`git init --quiet --bare $repository`, "GIT_WORK_TREE" => nothing))
        run(`git --git-dir=$repository config core.bare false`)
        run(`git --git-dir=$repository config filter.warmd-digest.clean "git hash-object --stdin"`)
        run(`git --git-dir=$repository config filter.warmd-digest.required true`)
        mkpath(joinpath(repository, "info"))
        # The daemon's tree also holds generated files. Only the listed ones count.
        write(joinpath(repository, "info", "exclude"), "*\n")
        write(joinpath(repository, "info", "attributes"), ATTRIBUTES)
        Base.Filesystem.rename(repository, folder)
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

"""Import the tree of `record` into the private repository, if it lacks it."""
function import_tree!(store::Store, record::Record)::Nothing
    success(pipeline(addenv(`git cat-file -e $(record.commit)`, git_variables(store)...); stderr = devnull)) && return nothing
    bundle = joinpath(record.folder, FILES.tree)
    git(store, "fetch", "--quiet", bundle, "+refs/heads/map:refs/warmd/imported-map")
    imported = chomp(git(store, "rev-parse", "refs/warmd/imported-map"))
    imported == record.commit || error("warmd: $(joinpath(record.folder, FILES.summary)) and $bundle name different trees")
    return nothing
end

"""The number of listed files that differ between the indexed tree and the tree of `record`."""
changed_files(store::Store, record::Record)::Int =
    count('\0', git(store, "diff", "--cached", "--name-only", "--no-renames", "-z", record.commit))

"""Each item of `record` that the changes from its tree to the indexed one can reach, with the reasons."""
function reached(store::Store, record::Record)::Vector{Pair{String, String}}
    map = Fallout.read_map(joinpath(record.folder, FILES.map))
    mapped = TOML.parse(git(store, "show", "-s", "--format=%b", record.commit))
    packages = unique!(append!(changed_packages(mapped, listed_packages()), edited_packages(store, map.layout.tests, record.commit, mapped)))
    isempty(packages) || return [name => "packages changed: $(join(packages, ", "))" for name in passes(record, false)]
    return withenv(() -> Fallout.select_testsets(store.tree, map, record.commit, ""; dependency_files = false), git_variables(store)...).reasons
end

"""The number of records that one selection compares with the tree. Each comparison takes about half a second."""
const COMPARED = 8

"""
Select the items of `wanted` that a change since their last pass can reach; `nothing` without a usable record.
Compare the tree with the closest records first. One record that no change reaches from suffices to skip an item.
An item that failed in the newest record that names it always runs: an older pass says nothing about a flaky test.
`gpu` tells whether the run holds a GPU: a GPU item's pass without one counts only for runs without one.
"""
function select(store::Store, wanted::AbstractSet{<:AbstractString}; gpu::Bool)::Union{Nothing, Selection}
    usable = filter!(record -> record.producer == map_producer(store), records(store))
    isempty(usable) && return nothing
    external = index_tree!(store)
    if !isnothing(external)
        println("WARMD-SKIPS unsafe map input: $external points outside the tree")
        return nothing
    end
    newest = Dict{String, Bool}()
    for record in usable
        foreach(name -> get!(newest, name, false), record.failed)
        foreach(name -> get!(newest, name, true), passes(record, gpu))
    end
    covered = Set{String}(name for name in wanted if get(newest, name, false))
    filter!(record -> !isdisjoint(passes(record, gpu), covered), usable)
    foreach(record -> import_tree!(store, record), usable)
    sort!(usable; by = record -> changed_files(store, record))
    left, compared, reasons = copy(covered), 0, Dict{String, Vector{String}}()
    for record in usable
        here = intersect(left, passes(record, gpu))
        (isempty(here) || compared == COMPARED) && continue
        compared += 1
        found = Dict{String, Vector{String}}()
        for (name, reason) in reached(store, record)
            name in here && push!(get!(Vector{String}, found, name), reason)
        end
        mergewith!((earlier, _) -> earlier, reasons, found)
        setdiff!(left, setdiff(here, keys(found)))
    end
    kept = [name => reason for name in sort!(collect(left)) for reason in get(reasons, name, ["its records differ more from this tree than $COMPARED others"])]
    return Selection(kept, covered)
end

"""Commit the listed files and packages; `nothing` when a link leads out of the tree, as no commit holds what it reads."""
snapshot!(store::Store)::Union{Nothing, String} = isnothing(index_tree!(store)) ? commit_tree!(store) : nothing

"""Build a record in a temporary folder of `folder` and publish it whole."""
function publish(build::Build, folder::AbstractString)::String where {Build}
    mkpath(folder)
    # `readdir` and `records` pass over a folder without a summary, so a partial record counts for nothing.
    staging = mktempdir(folder; prefix = "partial-")
    build(staging)
    place = joinpath(folder, string(round(Int, 1000 * time()), "-", getpid()))
    Base.Filesystem.rename(staging, place)
    return place
end

"""
Record the run that gave `outcomes`. It started from the tree `commit` at world age `world`.
An item that passed without a body ran in a way that no map can follow, so no record names it.
"""
function record!(store::Store, paths::Paths, package::Module, setups::AbstractVector{Module}, outcomes::AbstractVector{Outcome}, commit::AbstractString, world::UInt)::Nothing
    snapshot!(store) == commit || error("the test run changed the listed tree or its packages")
    git(store, "update-ref", "refs/heads/map", commit)
    passed = filter(outcome -> outcome.passed && !isnothing(outcome.body), outcomes)
    publish(records_folder(store.folder)) do staging
        git(store, "bundle", "create", "--quiet", joinpath(staging, FILES.tree), "refs/heads/map")
        withenv(git_variables(store)...) do
            Fallout.CompiledMap.build(
                store.tree, joinpath(staging, FILES.map), Dict{String, Function}(outcome.name => outcome.body for outcome in passed);
                package, setups, milliseconds = Dict(outcome.name => round(Int, 1000 * outcome.seconds) for outcome in passed), world,
                paths.tests, paths.sources, runner = paths.settings, paths.project, commit,
            )
        end
        summary = Dict("commit" => commit, "producer" => map_producer(store), "written" => time(),
                       "passed" => [outcome.name for outcome in passed if !outcome.lacked_gpu],
                       "passed_without_gpu" => [outcome.name for outcome in passed if outcome.lacked_gpu], "failed" => [outcome.name for outcome in outcomes if !outcome.passed])
        open(io -> TOML.print(io, summary; sorted = true), joinpath(staging, FILES.summary), "w")
    end
    return nothing
end

"""The number of passes of one item that `prune!` keeps: about one for each branch that is under work."""
const KEPT_PASSES = 8

"""
Delete each record that is the newest to name no item, and that holds no pass among its items' last `KEPT_PASSES`.
Count a GPU item's passes without a GPU apart.
Delete each record of another runner after 3 days, and each partial one after a day.
"""
function prune!(store::Store)::Nothing
    counts, named = Dict{Tuple{String, Bool}, Int}(), Set{String}()
    for record in records(store)
        if record.producer != map_producer(store)
            time() - record.written > 3 * 86400 && rm(record.folder; recursive = true, force = true)
            continue
        end
        held = [(name, lacked_gpu) for (names, lacked_gpu) in ((record.passed, false), (record.passed_without_gpu, true)) for name in names]
        needed = any(pass -> get(counts, pass, 0) < KEPT_PASSES, held) || !issubset(record.failed, named)
        foreach(pass -> counts[pass] = get(counts, pass, 0) + 1, held)
        union!(named, first.(held), record.failed)
        needed || rm(record.folder; recursive = true, force = true)
    end
    for path in readdir(records_folder(store.folder); join = true)
        startswith(basename(path), "partial-") && time() - mtime(path) > 86400 && rm(path; recursive = true, force = true)
    end
    return nothing
end

end
