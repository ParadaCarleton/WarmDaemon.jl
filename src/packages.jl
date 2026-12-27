"""
Each package of `manifest` with its source: the tree hash of a registry or git package, the path of a path package, and
an empty string for a standard library.
"""
function package_sources(manifest::AbstractString)::Dict{Base.PkgId, String}
    listed = Base.get_deps(TOML.parsefile(manifest))
    return Dict{Base.PkgId, String}(Base.PkgId(Base.UUID(entry["uuid"]), name) => get(entry, "git-tree-sha1", get(entry, "path", ""))
                                    for (name, entries) in listed for entry in entries)
end

"""The entry in `manifest` of each package that it takes from a path."""
path_entries(manifest::AbstractString)::Dict{Base.PkgId, Dict{String, Any}} =
    Dict{Base.PkgId, Dict{String, Any}}(Base.PkgId(Base.UUID(entry["uuid"]), name) => entry
                                        for (name, entries) in Base.get_deps(TOML.parsefile(manifest)) for entry in entries if haskey(entry, "path"))

"""The folder of each package that `manifest` takes from a path."""
path_packages(manifest::AbstractString)::Dict{Base.PkgId, String} =
    Dict{Base.PkgId, String}(id => rstrip(normpath(dirname(manifest), entry["path"]), '/') for (id, entry) in path_entries(manifest))

"""
The extensions that each path package of `manifest` declares, with their triggers. The tree hash of any other package
covers its extensions. Julia reads a dependency's extensions from the manifest, and those of the active project from its own file.
"""
function declared_extensions(manifest::AbstractString)::Dict{Base.PkgId, Dict{String, String}}
    declared = Dict{Base.PkgId, Dict{String, String}}()
    folders = path_packages(manifest)
    for (package, entry) in path_entries(manifest)
        project = Base.env_project_file(folders[package])
        declared[package] = Dict{String, String}()
        own = project isa String ? TOML.parsefile(project) : Dict{String, Any}()
        for (file, table) in (("project", own), ("manifest", entry)), (extension, triggers) in get(table, "extensions", Dict{String, Any}())
            declared[package]["$extension of $(package.name) in its $file"] = join(vcat(triggers), " ")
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
