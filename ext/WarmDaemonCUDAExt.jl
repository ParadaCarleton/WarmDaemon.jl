"""
The CUDA device probe, and the compiler of a run's kernels.
A kernel fault leaves a sticky error in its CUDA context, and every later call there fails, so a daemon must not serve
another run from it.
"""
module WarmDaemonCUDAExt

using CUDACore: CUDACore, CuDevice, CuPrimaryContext, device!, device_synchronize, deviceid, devices, functional, isactive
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

"""
Compile a kernel to device code and keep it in CUDA.jl's cache. Return whether the process lacked it.
The lock is the one that a launch takes, so an item that needs the same kernel waits for it.
"""
function compile_kernel(callee::Type, arguments::Type, options::NamedTuple)::Bool
    source = CUDACore.methodinstance(callee, arguments)
    job = CUDACore.CompilerJob(source, CUDACore.compiler_config(CUDACore.device(); options...))
    @lock CUDACore.cufunction_lock begin
        known = CUDACore.GPUCompiler.cached_results(CUDACore.CUDACompilerResults, job)
        lacked = isnothing(known) || isnothing(known.image)
        lacked && CUDACore.compile_or_lookup(job)
        return lacked
    end
end

"""
Report each kernel to `WarmDaemon.Kernels` where CUDA.jl links it for its first launch, with the seconds that this took.
GPUCompiler's compile hook would report it too, but turns off the launch cache while it is set.
A CUDA.jl without `KernelLinker` reports nothing, so no kernel is compiled ahead.
"""
function report_kernels()::Nothing
    isdefined(CUDACore, :KernelLinker) || return nothing
    Core.eval(CUDACore, quote
        function (linker::KernelLinker)()
            start = time_ns()
            try
                return cufunction_link(methodinstance(linker.ft, linker.tt); linker.kw...)
            finally
                $(WarmDaemon.Kernels.note_use!)(linker.ft, linker.tt, linker.kw, (time_ns() - start) / 1e9)
            end
        end
    end)
    WarmDaemon.note_own_method!(Tuple{CUDACore.KernelLinker})
    WarmDaemon.Kernels.COMPILER[] = () -> functional() ? compile_kernel : nothing
    return nothing
end

function __init__()::Nothing
    push!(WarmDaemon.DEVICE_PROBES, context_problem)
    # A process that writes a package image cannot change another package's methods.
    ccall(:jl_generating_output, Cint, ()) == 0 && report_kernels()
    return nothing
end

end
