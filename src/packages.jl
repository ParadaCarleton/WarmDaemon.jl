"""
Each package of `manifest` with its source: the tree hash of a registry or git package, the path of a path package, and
an empty string for a standard library.
"""
function package_sources(manifest::AbstractString)::Dict{Base.PkgId, String}
    listed = Base.get_deps(TOML.parsefile(manifest))
    return Dict{Base.PkgId, String}(Base.PkgId(Base.UUID(entry["uuid"]), name) => get(entry, "git-tree-sha1", get(entry, "path", ""))
                                    for (name, entries) in listed for entry in entries)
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
