#=
Julia's runtime writes its compile trace to the stream that `stderr` was at the first trace line, and keeps that stream for the
whole process. During a run, `stderr` is the client's socket, and the socket closes when the run ends. A later trace line then
fails with EBADF, and aborts the process once the socket's memory is used again. So the daemon binds the trace to a pipe it
keeps, and writes each trace line to its journal.

A profile signal (SIGUSR1 on Linux, SIGINFO on macOS) turns the trace on until its one-second profile ends. While a run's usage
sampler holds the profiler, that profile does not start, so the trace stays on. A request that follows a trace line turns off a
trace left on.
A run's own `@trace_compile` writes to the journal too. It must end before its run ends: the runtime counts turn-ons in one byte,
and a turn-off at a count of 0 leaves the trace on for good.
=#

"""The daemon's end of the compile trace: the pipe the runtime writes trace lines to, and the probe lines read back from it."""
struct CompileTrace
    writer::Base.PipeEndpoint
    answers::Channel{String}
end

"""The compile trace of this daemon. `own_compile_trace!` binds it once, before the first request."""
const TRACE = Ref{CompileTrace}()

"""The start of each probe's mark line. A trace line starts with `#=` or `precompile(`, never with this mark."""
const PROBE_MARK = "\x1eWARMD-TRACE-MARK "
"""Seconds a probe waits for its mark to come back through the pipe."""
const PROBE_SECONDS = 30.0
"""The number of the next mark. A probe also compiles a new specialization of `compile_trace_probe` with its number."""
const PROBES = Threads.Atomic{Int}(0)
"""Whether the reader journaled a trace line since the last probe. Only then can a trace be on that a request must turn off."""
const TRACE_SEEN = Threads.Atomic{Bool}(false)

"""Compile once for each new `N`. The trace records only compiled code, and a constant result compiles nothing."""
function compile_trace_probe(::Val{N}, x::Int)::Int where {N}
    return x + N
end

"""Compile a new specialization of `compile_trace_probe` with a dynamic call, and return its number."""
function compile_probe()::Int
    number = Threads.atomic_add!(PROBES, 1)
    compile_trace_probe(Val(number), 1)
    return number
end

"""
Write the mark of probe `number` through the trace pipe, after any trace line of its compile.
Return whether the trace recorded the compile, or `nothing` when the mark does not come back in `PROBE_SECONDS`.
"""
function probe_recorded(trace::CompileTrace, number::Integer; timeout::Real = PROBE_SECONDS)::Union{Bool, Nothing}
    mark = string(PROBE_MARK, number)
    late = string(mark, " late")
    timer = Timer(_ -> put!(trace.answers, late), timeout)
    try
        errormonitor(@async try
            write(trace.writer, mark * "\n")
        catch problem
            problem isa Base.IOError || rethrow()
            put!(trace.answers, late)
            journal_or_drop("warmd: cannot write a compile trace probe: ", sprint(showerror, problem))
        end)
        recorded = false
        while true
            answer = take!(trace.answers)
            answer == mark && return recorded
            answer == late && return nothing
            # `Val{12}` is no part of `Val{123}`, so a line matches one probe only.
            recorded |= occursin("Val{$number}", answer)
        end
    finally
        close(timer)
    end
end

"""Return whether the compile trace is on, or `nothing` when the pipe gives no answer."""
compile_trace_on(trace::CompileTrace = TRACE[])::Union{Bool, Nothing} = probe_recorded(trace, compile_probe())

"""Wait until the reader took every line written so far, with no compile. Return `false` when the pipe gives no answer."""
trace_drained(trace::CompileTrace = TRACE[])::Bool = !isnothing(probe_recorded(trace, Threads.atomic_add!(PROBES, 1)))

"""
Journal `parts`, or drop them when the journal cannot take them. A full journal must stop neither the trace reader nor a request.
A failed write to the daemon's `IOStream` throws `SystemError` from its flush, and one to a pipe throws `IOError`.
"""
function journal_or_drop(parts...)::Nothing
    try
        journal(parts...)
    catch problem
        problem isa Union{Base.IOError, SystemError} || rethrow()
    end
    return nothing
end

"""
Read trace lines until the pipe closes. Send probe lines and marks to `answers`, and journal each other line.
A client gets no trace line: one written after DaemonMode's exit code line would hide the exit code from the client.
"""
function read_trace(reader::IO, answers::AbstractChannel{String})::Nothing
    pending = IOBuffer()
    for line in eachline(reader)
        mark = findfirst(PROBE_MARK, line)
        if !isnothing(mark)
            start = first(mark)
            write(pending, SubString(line, firstindex(line), prevind(line, start)))
            put!(answers, SubString(line, start))
            continue
        end
        write(pending, line)
        record = String(take!(pending))
        if occursin("compile_trace_probe", record)
            put!(answers, record)
        else
            TRACE_SEEN[] = true
            journal_or_drop("warmd: compile trace: ", record)
        end
    end
    journal_or_drop("warmd: the compile trace pipe closed")
    return nothing
end

"""
Bind the runtime's compile trace to a new pipe for the rest of the process, and start the task that reads it.
Call it once, before any request, and before any compile trace line. Fail when the trace already writes elsewhere.
"""
function own_compile_trace!()::Nothing
    Base.JLOptions().trace_compile == C_NULL || error("warmd: the daemon cannot run with --trace-compile")
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async = true, writer_supports_async = true)
    trace = CompileTrace(pipe.in, Channel{String}(Inf))
    errormonitor(@async read_trace(pipe.out, trace.answers))
    # A random start keeps the probes clear of any specialization that an image or a cache already compiled.
    PROBES[] = rand(Random.RandomDevice(), 1:typemax(Int32))
    # The runtime binds the stream at its first trace line. Off the I/O thread it writes a line for `stderr` to fd 2, so fd 2 points
    # at the pipe too. The restore of `redirect_stderr` leaves fd 2 on the pipe (the old stream's descriptor is 2), so fd 2 returns by hand.
    saved = Libc.dup(RawFD(2))
    number = try
        redirect_stderr(pipe.in) do
            ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
            try
                compile_probe()
            finally
                ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
            end
        end
    finally
        Libc.dup(saved, RawFD(2))
        ccall(:close, Cint, (RawFD,), saved)
    end
    probe_recorded(trace, number) === true || error("warmd: the compile trace already writes to another stream, which a run can close")
    # The mark came back after every line of the bind's own window, and that trace is off.
    TRACE_SEEN[] = false
    TRACE[] = trace
    return nothing
end

"""
Wait for the profile of a signal's peek to end, since Julia then turns off the trace it turned on.
Return `false` when the profiler still runs: a turn-off before Julia's own would take the count below 0.
Between requests no sampler runs, so only a peek holds the profiler.
"""
function peek_ended()::Bool
    Profile.is_running() || return true
    seconds = 2 * ccall(:jl_get_profile_peek_duration, Cdouble, ()) + 1
    timedwait(() -> !Profile.is_running(), seconds; pollint = 0.05) === :ok && return true
    journal_or_drop("warmd: the profiler still runs between requests after ", seconds, " s; a later request checks the compile trace")
    return false
end

"""
Turn off a compile trace that is on, and journal it: no run turns the trace on and leaves it on on purpose.
Probe only after a trace line, since each probe compiles a new specialization. Check the pipe at every call after a peek.
Return a restart reason when the trace pipe gives no answer, else `nothing`.
"""
function stop_left_trace!()::Union{String, Nothing}
    peek_ended() || return nothing
    # The drain takes far longer than the two statements between Julia's profiler stop and its turn-off.
    trace_drained() || return "the compile trace pipe gave no answer in $PROBE_SECONDS s"
    TRACE_SEEN[] || return nothing
    TRACE_SEEN[] = false
    stopped = 0
    while true
        on = compile_trace_on()
        isnothing(on) && return "the compile trace pipe gave no answer in $PROBE_SECONDS s"
        on || break
        # The runtime counts each turn-on in one byte.
        stopped < typemax(UInt8) || return "the compile trace stayed on after $stopped turn-offs"
        ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
        stopped += 1
    end
    stopped > 0 && journal_or_drop("warmd: turned off a compile trace left on ", stopped, " time(s); a profile signal during a sampled run turns it on")
    return nothing
end
