#=
Detect warm-daemon state that a restart or a cache drop must fix: failed extensions, and fields or signatures that name
a replaced type. Revise 3.13+ redefines structs and re-evaluates the tracked code that names them; the runner's cached
test modules are untracked, so `revise_gate` drops them when only they name a replaced type.
=#

"""Package modules loaded from a path under `tree`, including extensions."""
function tree_modules(tree::AbstractString)::Vector{Module}
    return [mod for mod in values(Base.loaded_modules) if (source = pathof(mod)) !== nothing && startswith(source, tree)]
end

"""A problem line for each extension that failed to load. Base logs the error, goes on without it, and never retries it."""
function extension_problems()::Vector{String}
    failed = @lock Base.require_lock copy(Base.EXT_DORMITORY_FAILED)
    return ["extension $(extension.id.name) of $(extension.parentid.name) failed to load" for extension in failed]
end

"""Whether `mod` is still the module its parent binds under its name; top-level and `Main` children always are."""
function module_is_current(mod::Module)::Bool
    parent = parentmodule(mod)
    (parent === mod || parent === Main) && return true
    return isdefined(parent, nameof(mod)) && getglobal(parent, nameof(mod)) === mod && module_is_current(parent)
end

"""Whether `name` is what its home module binds under that name; unbound names (closures) count as current."""
function type_name_is_current(name::Core.TypeName)::Bool
    module_is_current(name.module) || return false
    (isdefined(name.module, name.name) && !Base.isdeprecated(name.module, name.name)) || return true
    bound = getglobal(name.module, name.name)
    bound isa Type || return true
    unwrapped = Base.unwrap_unionall(bound)
    return unwrapped isa DataType && unwrapped.name === name
end

"""The kinds of `Type{T}` and its egality dual since Julia 1.14, each holding `T` in field `T`; `Union{}` before 1.14, where `Type{T}` is a `DataType`."""
const TYPE_KIND = isdefined(Core, :TypeEq) ? Union{getglobal(Core, :TypeEq), getglobal(Core, :TypeEgal)} : Union{}

"""Add to `found` the type names reachable through the parameters, unions and bounds of `type`."""
function type_names!(found::Set{Core.TypeName}, seen::Base.IdSet{Any}, type::Any)::Nothing
    type in seen && return nothing
    push!(seen, type)
    if type isa DataType
        push!(found, type.name)
        foreach(param -> type_names!(found, seen, param), type.parameters)
    elseif type isa TYPE_KIND
        type_names!(found, seen, getfield(type, :T))
    elseif type isa Union
        type_names!(found, seen, type.a)
        type_names!(found, seen, type.b)
    elseif type isa UnionAll
        type_names!(found, seen, type.var)
        type_names!(found, seen, type.body)
    elseif type isa TypeVar
        type_names!(found, seen, type.lb)
        type_names!(found, seen, type.ub)
    elseif type isa Core.TypeofVararg
        isdefined(type, :T) && type_names!(found, seen, type.T)
    end
    return nothing
end

"""Stale type names that `type` mentions; `verdicts` caches the answer per name."""
function stale_names(type::Any, verdicts::Dict{Core.TypeName, Bool})::Vector{Core.TypeName}
    found = Set{Core.TypeName}()
    type_names!(found, Base.IdSet{Any}(), type)
    return [name for name in found if !get!(() -> type_name_is_current(name), verdicts, name)]
end

"""`mod` and every module nested in it, added to `found`."""
function nested_modules!(found::Base.IdSet{Module}, mod::Module)::Base.IdSet{Module}
    mod in found && return found
    push!(found, mod)
    for symbol in names(mod; all = true)
        (isdefined(mod, symbol) && !Base.isdeprecated(mod, symbol)) || continue
        inner = getglobal(mod, symbol)
        inner isa Module && parentmodule(inner) === mod && nested_modules!(found, inner)
    end
    return found
end

"""Messages for stale types in the bindings of `tree`: aliases, constant values, struct fields, supertypes."""
function stale_bindings(tree::Base.IdSet{Module}, verdicts::Dict{Core.TypeName, Bool})::Vector{String}
    messages = String[]
    report!(label::String, type::Any) = for name in stale_names(type, verdicts)
        push!(messages, "$label names stale $(name.module).$(name.name)")
    end
    for mod in tree, symbol in names(mod; all = true)
        (isdefined(mod, symbol) && !Base.isdeprecated(mod, symbol)) || continue
        bound = getglobal(mod, symbol)
        bound isa Module && continue
        report!("binding $mod.$symbol", bound isa Type ? bound : typeof(bound))
        struct_type = bound isa Type ? Base.unwrap_unionall(bound) : nothing
        (struct_type isa DataType && parentmodule(bound) === mod) || continue
        report!("supertype of $mod.$symbol", supertype(struct_type))
        Base.datatype_fieldcount(struct_type) === nothing && continue  # abstract types and unbounded tuples have no fields
        for (field, field_type) in zip(fieldnames(struct_type), struct_type.types)
            report!("field $mod.$symbol.$field", field_type)
        end
    end
    return messages
end

"""Methods that apply to instances of `type`, from `(::Type)(args...)` definitions."""
function functor_methods(type::Type)::Vector{Method}
    matches = Base._methods_by_ftype(Tuple{type, Vararg{Any}}, -1, Base.get_world_counter())
    return matches === nothing ? Method[] : [match.method for match in matches]
end

"""Messages for stale types in the signatures of methods defined in `tree`, found through every function and type bound in a loaded module."""
function stale_methods(tree::Base.IdSet{Module}, verdicts::Dict{Core.TypeName, Bool})::Vector{String}
    messages = String[]
    seen = Base.IdSet{Any}()
    scanned = Base.IdSet{Module}()
    foreach(mod -> nested_modules!(scanned, mod), union(Set(values(Base.loaded_modules)), tree, Set([Base, Core])))
    for mod in scanned, symbol in names(mod; all = true)
        (isdefined(mod, symbol) && !Base.isdeprecated(mod, symbol)) || continue
        bound = getglobal(mod, symbol)
        ((bound isa Function || bound isa Type) && !(bound in seen)) || continue
        push!(seen, bound)
        candidates = collect(Method, methods(bound))
        unwrapped = bound isa Type ? Base.unwrap_unionall(bound) : nothing
        (unwrapped isa DataType && unwrapped.name.module in tree) && append!(candidates, functor_methods(bound))
        for method in candidates
            method.module in tree || continue
            for name in stale_names(method.sig, verdicts)
                push!(messages, "method $(method.name) at $(method.file):$(method.line) names stale $(name.module).$(name.name)")
            end
        end
    end
    return messages
end

"""Report tracked signatures with stale types or no exact live method under `tree`."""
function stale_tracked_methods(tree::AbstractString)::Vector{String}
    messages = String[]
    verdicts = Dict{Core.TypeName, Bool}()
    world = Base.get_world_counter()
    @lock Revise.revise_lock for data in values(Revise.pkgdatas)
        startswith(Revise.basedir(data), tree) || continue
        for (file, info) in zip(Revise.srcfiles(data), data.fileinfos), (mod, expressions) in info.mod_exs_infos
            for records in values(expressions)
                records === nothing && continue
                for record in records
                    record isa Revise.SigInfo || continue
                    signature = record.sig
                    names = stale_names(signature, verdicts)
                    matches = Base._methods_by_ftype(signature, record.mt, -1, world)
                    live = any(match -> match.method.sig == signature, matches)
                    isempty(names) && live && continue
                    label = "tracked method $signature in $mod at $(joinpath(Revise.basedir(data), file))"
                    for name in names
                        push!(messages, "$label names stale $(name.module).$(name.name)")
                    end
                    live || push!(messages, "$label has no live method")
                end
            end
        end
    end
    return unique!(messages)
end

"""Messages for stale type references in the fields and method signatures of `roots` and their submodules. Call through `invokelatest`."""
function stale_references(roots::Vector{Module})::Vector{String}
    tree = Base.IdSet{Module}()
    foreach(root -> nested_modules!(tree, root), roots)
    verdicts = Dict{Core.TypeName, Bool}()
    return unique!(vcat(stale_bindings(tree, verdicts), stale_methods(tree, verdicts)))
end
