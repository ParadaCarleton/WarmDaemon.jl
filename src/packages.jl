"""
Each package of `manifest` with its source: the tree hash of a registry or git package, the path of a path package, and
an empty string for a standard library.
"""
function package_sources(manifest::AbstractString)::Dict{Base.PkgId, String}
    listed = Base.get_deps(TOML.parsefile(manifest))
    return Dict{Base.PkgId, String}(Base.PkgId(Base.UUID(entry["uuid"]), name) => get(entry, "git-tree-sha1", get(entry, "path", ""))
                                    for (name, entries) in listed for entry in entries)
end

"""The folder of each package that `manifest` takes from a path."""
path_packages(manifest::AbstractString)::Dict{Base.PkgId, String} =
    Dict{Base.PkgId, String}(Base.PkgId(Base.UUID(entry["uuid"]), name) => rstrip(normpath(dirname(manifest), entry["path"]), '/')
                             for (name, entries) in Base.get_deps(TOML.parsefile(manifest)) for entry in entries if haskey(entry, "path"))

"""
The extensions that the path packages of `manifest` declare, each with its triggers. The tree hash of any other package
covers its extensions.
"""
function declared_extensions(manifest::AbstractString)::Dict{String, String}
    declared = Dict{String, String}()
    for (package, folder) in path_packages(manifest)
        project = Base.env_project_file(folder)
        project isa String || continue
        for (extension, triggers) in get(TOML.parsefile(project), "extensions", Dict{String, Any}())
            declared["$extension of $(package.name)"] = join(vcat(triggers), " ")
        end
    end
    return declared
end

"""
The preferences of each package in `listed` that has some, as Julia looks them up: by the package's UUID in each project.
A merged lookup of all names would let an entry that Julia ignores hide the one it reads.
"""
function package_preferences(listed::AbstractSet{Base.PkgId})::Dict{Base.PkgId, Dict{String, Any}}
    named = keys(Base.get_preferences())
    found = Dict{Base.PkgId, Dict{String, Any}}(id => Base.get_preferences(id.uuid) for id in listed if id.name in named)
    return filter!(!isempty ∘ last, found)
end
