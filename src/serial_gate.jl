"""
Dispatch pending items to worker tasks in priority order.
Limit concurrent serial items to the configured number of slots.
Wait for a slot when none of the remaining items can start.
"""
module SerialGate

public Dispatcher, next!, enter!, finish!, close!

"""
Track pending items and the serial items that hold a slot.
The queues hold indices in reverse start order. Read and change them and `held` inside `lock`.
"""
mutable struct Dispatcher{T, F}
    const items::Vector{T}
    const serial::Vector{Int}
    const shared::Vector{Int}
    const is_serial::F
    const limit::Int
    const lock::Threads.Condition
    held::Vector{T}
    closed::Bool

    """Classify the pending items and set a positive serial limit."""
    function Dispatcher(pending::AbstractVector{T}, is_serial::F; limit::Integer) where {T, F}
        limit >= 1 || throw(ArgumentError("serial item limit must be at least 1, got $limit"))
        items = collect(T, pending)
        serial, shared = Int[], Int[]
        for index in length(items):-1:1
            push!(is_serial(items[index]) ? serial : shared, index)
        end
        return new{T, F}(items, serial, shared, is_serial, Int(limit), Threads.Condition(), T[], false)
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
            if !isempty(serial) && length(dispatcher.held) < dispatcher.limit &&
               (isempty(shared) || last(serial) < last(shared))
                item = dispatcher.items[pop!(serial)]
                push!(dispatcher.held, item)
                return item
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
        while !dispatcher.closed && serial && length(dispatcher.held) == dispatcher.limit
            wait(dispatcher.lock)
        end
        dispatcher.closed && return false
        serial && push!(dispatcher.held, item)
        return true
    end
end

"""
Release the slot of `item` from `next!` or `enter!`. Wake the waiting workers.
Fail when `item` holds no slot: a second `finish!` of one item would free the slot of another.
"""
function finish!(dispatcher::Dispatcher{T}, item::T)::Nothing where {T}
    Base.@lock dispatcher.lock begin
        if dispatcher.is_serial(item)
            index = findfirst(==(item), dispatcher.held)
            isnothing(index) && error("finish! of a serial item that holds no slot")
            deleteat!(dispatcher.held, index)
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
