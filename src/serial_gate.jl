"""
Dispatch pending items to worker tasks in priority order.
Limit concurrent serial items to the configured number of slots.
Wait for a slot when none of the remaining items can start.
"""
module SerialGate

public Dispatcher, next!, enter!, finish!, close!

"""
Track pending items and occupied serial slots.
The queues hold indices in reverse start order. Read and change them inside `lock`.
"""
mutable struct Dispatcher{T, F}
    const items::Vector{T}
    const serial::Vector{Int}
    const shared::Vector{Int}
    const is_serial::F
    const limit::Int
    const lock::Threads.Condition
    running::Int
    closed::Bool

    """Classify the pending items and set a positive serial limit."""
    function Dispatcher(pending::AbstractVector{T}, is_serial::F; limit::Integer) where {T, F}
        limit >= 1 || throw(ArgumentError("serial item limit must be at least 1, got $limit"))
        items = collect(T, pending)
        serial, shared = Int[], Int[]
        for index in length(items):-1:1
            push!(is_serial(items[index]) ? serial : shared, index)
        end
        return new{T, F}(items, serial, shared, is_serial, Int(limit), Threads.Condition(), 0, false)
    end
end

"""
Remove and return the first item eligible to start.
Wait while only serial items remain and all slots are occupied.
Return `nothing` when the queue is empty or closed.
Hold the returned item's slot until `finish!`.
"""
function next!(dispatcher::Dispatcher{T})::Union{Nothing, T} where {T}
    Base.@lock dispatcher.lock begin
        while true
            dispatcher.closed && return nothing
            serial, shared = dispatcher.serial, dispatcher.shared
            if !isempty(serial) && dispatcher.running < dispatcher.limit &&
               (isempty(shared) || last(serial) < last(shared))
                dispatcher.running += 1
                return dispatcher.items[pop!(serial)]
            end
            isempty(shared) || return dispatcher.items[pop!(shared)]
            isempty(serial) && return nothing
            wait(dispatcher.lock)
        end
    end
end

"""Reserve a slot for a serial item from another lane. Return false after `close!`."""
function enter!(dispatcher::Dispatcher{T}, item::T)::Bool where {T}
    Base.@lock dispatcher.lock begin
        serial = dispatcher.is_serial(item)
        while !dispatcher.closed && serial && dispatcher.running == dispatcher.limit
            wait(dispatcher.lock)
        end
        dispatcher.closed && return false
        serial && (dispatcher.running += 1)
        return true
    end
end

"""Release the slot of `item` from `next!` or `enter!`. Wake the waiting workers."""
function finish!(dispatcher::Dispatcher{T}, item::T)::Nothing where {T}
    Base.@lock dispatcher.lock begin
        if dispatcher.is_serial(item)
            dispatcher.running > 0 || error("finish! of a serial item that holds no slot")
            dispatcher.running -= 1
            notify(dispatcher.lock; all = true)
        end
    end
    return nothing
end

"""Hand out no further items: every waiting and every later `next!` returns `nothing`."""
function close!(dispatcher::Dispatcher)::Nothing
    Base.@lock dispatcher.lock begin
        dispatcher.closed = true
        notify(dispatcher.lock; all = true)
    end
    return nothing
end

end
