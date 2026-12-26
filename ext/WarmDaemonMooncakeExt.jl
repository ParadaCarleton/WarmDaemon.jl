"""
Drop Mooncake's derived rules after each code change. Mooncake can carry a rule across a change while the differentiated
function's own methods stay the same. It does not track what an `rrule!!` or its pullback calls, so a gradient would run
the old code without an error.
"""
module WarmDaemonMooncakeExt

using Mooncake: Mooncake
using WarmDaemon: WarmDaemon

function __init__()::Nothing
    isdefined(Mooncake, :empty_mooncake_caches!) || error("warmd needs Mooncake 0.5.27 or later for cache invalidation")
    push!(WarmDaemon.CODE_CHANGE_HOOKS, Mooncake.empty_mooncake_caches!)
    return nothing
end

end
