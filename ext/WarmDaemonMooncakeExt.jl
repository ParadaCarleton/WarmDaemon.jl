"""
Clear Mooncake's shared interpreter caches after a code change.
A derived rule can keep old code when an edit changes a function called by `rrule!!` or its pullback.
"""
module WarmDaemonMooncakeExt

using Mooncake: Mooncake
using WarmDaemon: WarmDaemon

"""Register Mooncake's cache reset as a code change hook."""
function __init__()::Nothing
    isdefined(Mooncake, :empty_mooncake_caches!) || error("warmd needs Mooncake 0.5.27 or later for cache invalidation")
    push!(WarmDaemon.CODE_CHANGE_HOOKS, Mooncake.empty_mooncake_caches!)
    return nothing
end

end
