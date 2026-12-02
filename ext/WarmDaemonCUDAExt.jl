"""
The CUDA device probe. A kernel fault leaves a sticky error in its CUDA context, and every later call there fails, so a
daemon must not serve another run from it.
"""
module WarmDaemonCUDAExt

using CUDACore: CuDevice, CuPrimaryContext, device!, device_synchronize, deviceid, devices, functional, isactive
using WarmDaemon: WarmDaemon

"""Seconds a probe waits for a device's pending work before it calls the device stuck."""
const PROBE_SECONDS = 30.0

"""
Why `device` cannot serve the next run, or `nothing`: its synchronization threw, or did not end within `PROBE_SECONDS`.
The synchronization runs in its own task: a hung kernel blocks it, and the restart that follows ends the process.
"""
function synchronize_problem(device::CuDevice)::Union{Nothing, String}
    probe = Threads.@spawn :default begin
        device!(device)
        device_synchronize()
    end
    timedwait(() -> istaskdone(probe), PROBE_SECONDS) === :ok ||
        return "CUDA device $(deviceid(device)) still had pending work $PROBE_SECONDS s after the last run"
    istaskfailed(probe) || return nothing
    return "CUDA device $(deviceid(device)) failed a synchronization, so its context is broken:\n" * sprint(showerror, probe.result)
end

"""
The first problem of a device whose context a run created, or `nothing`. A daemon that never used CUDA has no active
context, and the probe creates none.
"""
function context_problem()::Union{Nothing, String}
    functional() || return nothing
    for device in devices()
        isactive(CuPrimaryContext(device)) || continue
        problem = synchronize_problem(device)
        isnothing(problem) || return problem
    end
    return nothing
end

function __init__()::Nothing
    push!(WarmDaemon.DEVICE_PROBES, context_problem)
    return nothing
end

end
