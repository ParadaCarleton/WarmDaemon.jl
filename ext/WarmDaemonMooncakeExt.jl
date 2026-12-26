"""
Drop Mooncake's derived rules after each code change. Mooncake can carry a rule across a change while the differentiated
function's own methods stay the same. It does not track what an `rrule!!` or its pullback calls, so a gradient would run
the old code without an error.
"""
module WarmDaemonMooncakeExt

using Mooncake: empty_mooncake_caches!
using WarmDaemon: WarmDaemon

function __init__()::Nothing
    push!(WarmDaemon.CODE_CHANGE_HOOKS, empty_mooncake_caches!)
    return nothing
end

end
