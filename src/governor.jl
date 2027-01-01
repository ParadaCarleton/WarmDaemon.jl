"""
The governor sets Julia's `--heap-target-increment` from the headroom under the tightest cgroup limit.
On Linux, the step includes an estimate of reusable resident memory.
Releases use the headroom the kernel reports.
A nonzero increment sets the next collection target relative to the heap left after a collection.
During detected swap bursts, the step counts only the headroom the kernel reports.
An automatic collection restores Julia's adaptive sizing after the increment changes to zero.
Sustained compilation limits the step to a third of the live heap: a large step can spread compiler objects over pages that the process keeps.
The governor runs while a job runs: between jobs another program holds the box's CPUs.
Each job appends its decisions to `governor.log` beside the daemon's status file.
"""
module Governor

using ..WarmDaemon: clock_text, trim_heap

const GIB = 2^30
const INTERVAL = 0.25  # seconds between readings
const RELEASE_GAP = 10  # seconds between releases, each a full collection
"""Minimum seconds between a trim or release and a trim before the next release."""
const TRIM_GAP = 2
const TRIM_MIN = GIB  # minimum estimated reusable bytes for a standalone trim
const FRUITLESS_BYTES = GIB ÷ 4  # a release that frees less than this changes nothing the next one would not
const MAX_BACKOFF = 4  # fruitless releases in a row that still double the gap: 10 s, 20 s, 40 s, 80 s, 160 s
const SWAP_HOLD = 10.0  # seconds a swap-out counts as swapping: the kernel swaps in bursts
const COMPILE_HOLD = 2.0  # seconds a compile counts after the last reading that saw one
const SWAP_RATE = 16 * 2^20  # bytes swapped out per second that count as swapping; an idle desktop trickles about 1 MiB

"""The byte limits of a governor."""
@kwdef struct Limits{Share <: Real}
    reserve::Int = 2GIB  # free memory left alone
    smallest::Int = GIB  # a smaller step collects more often than Julia's default
    largest::Int = 4GIB
    pressure::Int = GIB  # with less free memory, release memory
    guard_share::Share = 0.1  # share of RAM that does not count as free: a system memory guard acts below it

    function Limits(reserve::Integer, smallest::Integer, largest::Integer, pressure::Integer,
                    guard_share::Share) where {Share <: Real}
        min(reserve, smallest, largest, pressure) >= 0 || throw(ArgumentError("governor limits must be nonnegative"))
        0 <= guard_share <= 1 || throw(ArgumentError("guard_share must be a share of RAM, from 0 to 1"))
        return new{Share}(reserve, smallest, largest, pressure, guard_share)
    end
end

"""The limits that each job's governor reads."""
const LIMITS = Ref{Limits}(Limits())

"""Check whether the limits disable both the increment and pressure-based release."""
disabled(limits::Limits)::Bool = iszero(limits.largest) && iszero(limits.pressure)

"""
The largest step that the job may have now: `limits.largest`, or a third of the `live` heap while it compiles.
Return zero, which leaves the step to Julia, when that third is under half the smallest step.
Julia's own step is 1.0 to 1.6 GiB at 4 to 5 GiB live in a cold test run.
It leaves the sweep out of a collection's cost, so it can fall under 300 MiB at 2.3 GiB live.
At 0.5 GiB live, a step of 1 GiB raised a compile's peak memory from 5 to 8 GiB and saved no time.
"""
function step_ceiling(limits::Limits, live::Integer, compiling::Bool)::Int
    compiling || return limits.largest
    third = Int(live) ÷ 3
    return third < limits.smallest ÷ 2 ? 0 : min(third, limits.largest)
end

"""
Take half the free memory above the reserve as the collector step. Raise it to the smallest step, then cut it to the `ceiling`.
Return zero if the free memory above the reserve is below the smallest step.
Return zero if the largest step is below the smallest step.
"""
function bounded_step(free::Integer, limits::Limits; ceiling::Integer = limits.largest)::Integer
    free <= limits.reserve && return 0
    spare = free - limits.reserve
    min(spare, limits.largest) < limits.smallest && return 0
    return Int(min(max(spare ÷ 2, limits.smallest), ceiling))
end

"""
Set Julia's own heap limit from `limit` bytes and return the effective limit.
The launcher computes the budget from RAM and the visible hard cgroup limits.
The stock collector schedules a full sweep when its measured heap exceeds 80% of the limit.
That heap counts half-empty pages.
With the hint as the limit, a long-lived daemon made every collection full with a third of its heap live.
Other full-sweep triggers still apply.
"""
function set_collection_limit!(limit::Integer)::UInt64
    limit > 0 || throw(ArgumentError("the collection limit must be positive"))
    ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), limit)
    return collection_limit()
end

"""Julia's internal heap limit in bytes."""
collection_limit()::UInt64 = ccall(:jl_gc_get_max_memory, UInt64, ())

"""The pages swapped out since boot, from the text of Linux's `/proc/vmstat`."""
function swapped_pages(text::AbstractString)::Int
    found = match(r"^pswpout (\d+)$"m, text)
    found === nothing && error("/proc/vmstat has no pswpout")
    return parse(Int, found[1]::AbstractString)
end

"""`vm_statistics64` of macOS's `<mach/vm_statistics.h>`; every count is in pages."""
struct VmStatistics64
    free_count::UInt32
    active_count::UInt32
    inactive_count::UInt32
    wire_count::UInt32
    zero_fill_count::UInt64
    reactivations::UInt64
    pageins::UInt64
    pageouts::UInt64
    faults::UInt64
    cow_faults::UInt64
    lookups::UInt64
    hits::UInt64
    purges::UInt64
    purgeable_count::UInt32
    speculative_count::UInt32
    decompressions::UInt64
    compressions::UInt64
    swapins::UInt64
    swapouts::UInt64
    compressor_page_count::UInt32
    throttled_count::UInt32
    external_page_count::UInt32  # file-backed
    internal_page_count::UInt32
    total_uncompressed_pages_in_compressor::UInt64
end

"""The send right to the macOS host port; each `mach_host_self` call adds a reference, so a process takes one."""
const MACH_HOST = OncePerProcess{Cuint}(() -> ccall(:mach_host_self, Cuint, ()))

"""The macOS kernel's page counts."""
function mac_statistics()::VmStatistics64
    statistics, count = Ref{VmStatistics64}(), Ref{Cuint}(sizeof(VmStatistics64) ÷ sizeof(Cint))
    # 4 is HOST_VM_INFO64.
    status = ccall(:host_statistics64, Cint, (Cuint, Cint, Ref{VmStatistics64}, Ref{Cuint}), MACH_HOST(), 4, statistics, count)
    status == 0 || error("host_statistics64 failed with kern_return_t $status")
    return statistics[]
end

"""Count available and swapped bytes. XNU includes speculative pages in both its free and file-backed counts."""
function mac_memory(statistics::Statistics, page::Integer)::@NamedTuple{available::Int, swapped::Int} where {Statistics}
    available = (Int(statistics.free_count) + Int(statistics.external_page_count) +
                 Int(statistics.purgeable_count) - Int(statistics.speculative_count)) * page
    return (; available, swapped = Int(statistics.swapouts) * page)
end

"""Estimate bytes available without swapping. Read bytes swapped out since boot."""
function host_memory()::@NamedTuple{available::Int, swapped::Int}
    page = Int(ccall(:getpagesize, Cint, ()))
    Sys.isapple() && return mac_memory(mac_statistics(), page)
    Sys.islinux() || error("the governor reads the memory of Linux and macOS")
    return (available = Int(Sys.free_physical_memory()), swapped = swapped_pages(read("/proc/vmstat", String)) * page)
end

"""
Whether bytes left for swap faster than `SWAP_RATE` within `SWAP_HOLD`, and what the next reading needs. `swapped` was
read between `started` and `finished`. The rate spans from the last read's start to this one's end, so a pause never
inflates it.
"""
function swap_reading(memory::NamedTuple, swapped::Integer, started::Integer, finished::Integer)::NamedTuple
    before, read_at = get(memory, :swapped, nothing), get(memory, :read_at, nothing)
    burst = before !== nothing && read_at !== nothing && swapped - before > SWAP_RATE * (finished - read_at) / 1e9
    swapped_at = burst ? finished : get(memory, :swapped_at, nothing)
    swapping = swapped_at !== nothing && (finished - swapped_at) / 1e9 < SWAP_HOLD
    return (; swapping, swapped, read_at = started, swapped_at)
end

"""The byte limit in the cgroup file `path`; `typemax(Int)` for `max` or a level without the memory controller."""
function read_limit(path::AbstractString)::Int
    isfile(path) || return typemax(Int)
    text = strip(read(path, String))
    return text == "max" ? typemax(Int) : parse(Int, text)
end

"""The bytes charged to `dir`, less inactive file cache that can be reclaimed without writeback."""
function working_set(dir::AbstractString)::Int
    stats = read(joinpath(dir, "memory.stat"), String)
    inactive = match(r"^inactive_file (\d+)$"m, stats)
    inactive === nothing && error("$dir/memory.stat has no inactive_file")
    cache = parse(Int, inactive[1]::AbstractString)
    current = parse(Int, read(joinpath(dir, "memory.current"), String))
    # The kernel files are separate snapshots. Ignore cache credit if the cache exceeds the charge.
    cache > current && return current
    # Charge dirty pages conservatively because memory.stat does not separate active and inactive dirty pages.
    writeback = sum(found -> parse(Int, found[1]::AbstractString), eachmatch(r"^file_(?:dirty|writeback) (\d+)$"m, stats); init = 0)
    return current - max(0, cache - writeback)
end

"""
Subtract the guard's reserve from host headroom.
Cap the result at the process's headroom.
"""
above_guard(available::Integer, total::Integer, limits::Limits; process_available::Integer = typemax(Int))::Int =
    min(Int(available) - round(Int, limits.guard_share * float(total)), process_available)

"""The least of `available` and the bytes left under each limit of cgroup `group` and its ancestors below `mount`."""
function free_bytes(mount::AbstractString, group::AbstractString, available::Integer)::Int
    free, parts = Int(available), split(group, '/'; keepempty = false)
    for depth in length(parts):-1:0
        dir = joinpath(mount, parts[1:depth]...)
        limit = min(read_limit(joinpath(dir, "memory.high")), read_limit(joinpath(dir, "memory.max")))
        limit == typemax(Int) || (free = min(free, limit - working_set(dir)))
    end
    return free
end

"""`struct mallinfo2` of glibc 2.33 and later (`malloc.h`): byte and chunk counts over all of glibc's arenas."""
struct MallInfo2
    arena::Csize_t
    ordblks::Csize_t
    smblks::Csize_t
    hblks::Csize_t
    hblkhd::Csize_t
    usmblks::Csize_t
    fsmblks::Csize_t
    uordblks::Csize_t
    fordblks::Csize_t
    keepcost::Csize_t
end

"""glibc's `mallinfo2`, or `C_NULL` off Linux and on a C library without it."""
const MALLINFO2 = OncePerProcess{Ptr{Cvoid}}() do
    Sys.islinux() || return C_NULL
    libc = Base.Libc.Libdl.dlopen("libc.so.6"; throw_error = false)
    libc === nothing && return C_NULL
    return Base.Libc.Libdl.dlsym_e(libc, :mallinfo2)
end

"""
glibc's counts over all of its arenas, or `nothing` without `mallinfo2`.
The walk can fault free chunk headers back from swap.
A collection waits until the walk ends, so all counts are from one side of it.
"""
function glibc_counts()::Union{Nothing, MallInfo2}
    mallinfo2 = MALLINFO2()
    return mallinfo2 == C_NULL ? nothing : ccall(mallinfo2, MallInfo2, ())
end

"""Size classes of Julia's small-object pools on 64-bit Julia (`JL_GC_N_POOLS` in Julia's `src/julia_internal.h`)."""
const POOL_CLASSES = 49

"""Bytes of a pool page with Julia's default pages (`GC_PAGE_SZ` in Julia's `src/gc-stock.h`)."""
const POOL_PAGE = 2^14

"""Julia's per-class counts of the pages its last sweep kept (`jl_gc_page_fragmentation_stats`), or `C_NULL` where Julia lacks them."""
const POOL_STATS = OncePerProcess{Ptr{NTuple{2, Csize_t}}}() do
    Sys.WORD_SIZE == 64 || return Ptr{NTuple{2, Csize_t}}(C_NULL)
    try
        cglobal(:jl_gc_pool_live_bytes)  # `pool_free_bytes` calls it too
        return cglobal(:jl_gc_page_fragmentation_stats, NTuple{2, Csize_t})
    catch
        return Ptr{NTuple{2, Csize_t}}(C_NULL)
    end
end

"""
Bytes in empty cells of the small-object pages that Julia's last sweep kept: their pages' bytes less the live small objects.
New objects of the same sizes fill them before Julia takes another page. 0 where Julia lacks the page counts.
"""
function pool_free_bytes()::Int
    stats = POOL_STATS()
    stats == C_NULL && return 0
    pages = sum((class::Int) -> Int(unsafe_load(stats, class)[2]), 1:POOL_CLASSES)
    return pages * POOL_PAGE - Int(ccall(:jl_gc_pool_live_bytes, Int64, ()))
end

"""Read total and anonymous resident bytes, and the bytes in swap, from Linux's `/proc/self/status`."""
function process_resident(text::AbstractString)::NamedTuple
    return (; total = status_bytes(text, r"^VmRSS:[ \t]+(\d+) kB$"m, "VmRSS"),
            anonymous = status_bytes(text, r"^RssAnon:[ \t]+(\d+) kB$"m, "RssAnon"),
            swapped = status_bytes(text, r"^VmSwap:[ \t]+(\d+) kB$"m, "VmSwap"))
end

"""The bytes in the line `name` of `/proc/self/status`."""
function status_bytes(text::AbstractString, pattern::Base.AbstractPattern, name::AbstractString)::Int
    line = match(pattern, text)
    line === nothing && error("/proc/self/status has no $name")
    return 1024 * parse(Int, line[1]::AbstractString)
end

"""Read the counters from one procfs snapshot."""
process_resident()::NamedTuple = process_resident(read("/proc/self/status", String))

"""Read how many bytes of this process are resident in RAM."""
function resident_bytes()::Int
    resident = Ref{Csize_t}()
    status = ccall(:uv_resident_set_memory, Cint, (Ref{Csize_t},), resident)
    status == 0 || Base.uv_error("read resident memory", status)
    return Int(resident[])
end

"""
Estimate reusable bytes: `anonymous` resident bytes less the bytes in use, at most the bytes on free lists.
Limit the estimate to resident bytes beyond the live heap.
glibc's free count includes pages released by `malloc_trim`. Its count of bytes in use excludes those pages.
The free lists bound the estimate because it also contains anonymous mappings that no allocator counts.
"""
reusable_bytes(anonymous::Integer, counts::NamedTuple, resident::Integer, live::Integer)::Int =
    clamp(min(Int(anonymous) - Int(counts.used), Int(counts.free)), 0, max(0, Int(resident) - Int(live)))

"""
Count the bytes in use and the free bytes of glibc's heaps and Julia's small-object pools.
Compiled code counts as in use. Return `nothing` without glibc's allocator counters.
"""
function allocator_counts()::Union{Nothing, NamedTuple}
    glibc = glibc_counts()
    glibc === nothing && return nothing
    pool = Int(ccall(:jl_gc_pool_live_bytes, Int64, ()))
    return (; used = Int(glibc.uordblks) + Int(glibc.hblkhd) + pool + Int(Base.jit_total_bytes()),
            free = Int(glibc.fordblks) + max(0, pool_free_bytes()))
end

const WALK_SHARE = 0.01  # target share of elapsed time for allocator walks
const WALK_GROWTH = GIB  # anonymous bytes, resident or in swap, gained since the last walk

"""
Estimate reusable memory between allocator walks.
glibc walks the free chunks under each arena's lock.
After a walk, wait its duration divided by `WALK_SHARE` before the next walk.
Between walks, subtract Julia's bytes in use and the saved residual from anonymous resident bytes.
The last walk's free lists bound this reading too, less the growth of Julia's bytes in use.
A collection raises the bound only at the next walk: it can unmap its buffers instead of filling the free lists.
Growth of `WALK_GROWTH` in anonymous memory triggers an early walk.
Count both resident and swapped pages when measuring growth.
The walk can bring swapped pages back into RAM.
"""
@kwdef mutable struct ReusableReader{Walk, Resident, InUse, Clock}
    walk::Walk = allocator_counts
    resident::Resident = process_resident
    in_use::InUse = Base.gc_live_bytes  # unlike the live heap, it counts the allocations since the last collection
    clock::Clock = time_ns
    other::Int = 0
    walked_free::Int = 0  # bytes on free lists at the last walk
    walked_in_use::Int = 0  # Julia's bytes in use at the last walk
    walk_at::UInt64 = UInt64(0)
    walk_above::Int = 0
end

"""Estimate reusable bytes and refresh the allocator reading when due."""
function (reader::ReusableReader)(live::Integer)::Int
    started = reader.clock()::UInt64
    resident = reader.resident()::NamedTuple
    if started < reader.walk_at && resident.anonymous + resident.swapped < reader.walk_above
        in_use = Int(reader.in_use()::Integer)
        free = reader.walked_free - max(0, in_use - reader.walked_in_use)
        return clamp(min(resident.anonymous - in_use - reader.other, free), 0, max(0, resident.total - Int(live)))
    end
    counts = reader.walk()::Union{Nothing, NamedTuple}
    ended = reader.clock()::UInt64
    reader.walk_at = ended + round(UInt64, (ended - started) / WALK_SHARE)
    current = reader.resident()::NamedTuple
    reader.walk_above = current.anonymous + current.swapped + WALK_GROWTH
    counts === nothing && return 0
    # A page can leave or enter RAM while the allocator walk is in progress.
    reusable = reusable_bytes(min(resident.anonymous, current.anonymous), counts, min(resident.total, current.total), live)
    in_use = Int(reader.in_use()::Integer)
    reader.other = current.anonymous - in_use - reusable
    reader.walked_free = counts.free
    reader.walked_in_use = in_use
    return reusable
end

"""Return a reader for a job. Report zero when the allocator walk is unavailable."""
host_reader(mallinfo2::Ptr)::Union{ReusableReader, Returns{Int}} =
    mallinfo2 == C_NULL ? Returns(0) : ReusableReader()

"""The cgroup v2 path in the text of `/proc/self/cgroup`, or `""` without one."""
function cgroup_path(text::AbstractString)::String
    found = match(r"^0::(.*)$"m, text)
    return found === nothing ? "" : String(found[1]::AbstractString)
end

"""Store `bytes` as the collector step; a Julia without the option throws."""
function store_increment!(bytes::Integer)::Nothing
    field = Base.fieldindex(Base.JLOptions, :heap_target_increment)
    unsafe_store!(Ptr{UInt64}(cglobal(:jl_options) + fieldoffset(Base.JLOptions, field)), UInt64(bytes))
    return nothing
end

"""
Run a full collection and trim glibc's free lists.
Return the observed drop in resident bytes.
"""
function release_host_memory(read_resident::ReadResident = resident_bytes)::Int where {ReadResident}
    before = read_resident()
    GC.gc(true)
    trim_heap()
    return max(0, before - read_resident())
end

"""Trim glibc's free lists. Return the observed drop in resident bytes."""
function trim_host_memory(read_resident::ReadResident = resident_bytes)::Int where {ReadResident}
    before = read_resident()
    trim_heap()
    return max(0, before - read_resident())
end

"""Count the releases or trims in a row that freed little, after `earlier` of them and one that freed `freed` bytes."""
count_fruitless(earlier::Integer, freed::Integer)::Int = freed < FRUITLESS_BYTES ? min(earlier + 1, MAX_BACKOFF) : 0

"""Collect in automatic mode to recompute the heap target."""
function collect_for_target()::Nothing
    ccall(:jl_gc_collect, Cvoid, (Cint,), GC.GC_AUTO)
    return nothing
end

"""Double the release gap for each fruitless release, up to the backoff limit."""
release_gap(fruitless::Integer)::Integer = RELEASE_GAP * 2^Int(clamp(fruitless, 0, MAX_BACKOFF))

"""
Check whether `free` bytes at `now` call for a release.
Wait `gap` seconds after the last release completed at `released`.
Both timestamps come from `time_ns()`.
"""
function release_due(free::Integer, released::Union{Nothing, Integer}, now::Integer, limits::Limits; gap::Real = RELEASE_GAP)::Bool
    return !disabled(limits) && free < limits.pressure && (released === nothing || (now - released) / 1e9 > gap)
end

"""Check whether `headroom` calls for a release, after the releases that `memory` records."""
release_due(headroom::Integer, memory::NamedTuple, now::Integer, limits::Limits)::Bool =
    release_due(headroom, memory.released, now, limits; gap = release_gap(memory.fruitless))

"""
Check whether to trim a process on a box that is `short` of memory: it swaps, or a release is due.
Require at least `TRIM_MIN` reusable bytes.
Enable these trims when the pressure limit is positive.
Wait `gap` seconds after the last trim or release completed at `trimmed`.
A trim cannot return the empty cells of Julia's pool pages, which `held` counts too. So trims for swapping that free little back off.
"""
function trim_due(held::Integer, short::Bool, trimmed::Union{Nothing, Integer}, now::Integer, limits::Limits;
                  gap::Real = RELEASE_GAP)::Bool
    return short && !iszero(limits.pressure) && held >= TRIM_MIN &&
           (trimmed === nothing || (now - trimmed) / 1e9 > gap)
end

"""Count reusable memory toward the collector step outside a swap burst."""
collector_headroom(headroom::Integer, reusable::Integer, swapping::Bool)::Integer =
    swapping ? headroom : headroom + reusable

"""Count the tasks that compile now. Return 0 where Julia does not count them."""
function compiling_tasks()::Int
    @static if isdefined(Base, :compiling_task_count)
        return Base.compiling_task_count()
    else
        return 0
    end
end

"""
Whether the job compiles, from the count of compiling `tasks` at `now`, and what the next reading needs.
Two readings in a row start it, so a short compile in a warm job leaves the step alone.
It ends `COMPILE_HOLD` seconds after the last reading that saw a compile.
"""
function compile_reading(memory::NamedTuple, tasks::Integer, now::Integer)::NamedTuple
    seen, before = tasks > 0, get(memory, :compiling, false)
    compiling = seen ? before || get(memory, :compile_seen, false) :
                before && (now - memory.compiled_at) / 1e9 < COMPILE_HOLD
    return (; compiling, compile_seen = seen, compiled_at = seen ? now : get(memory, :compiled_at, nothing))
end

"""
Choose a step and an action.
Keep the largest increment that may still be in the collector's target.
Collect if that increment exceeds the free memory.
While the job compiles, collect also if it exceeds both twice the step and the smallest step.
The live heap moves the step of a job that compiles, so a small drop of the step collects nothing.
Use kernel headroom to decide releases.
Count reusable memory toward the increment outside a swap burst.
Return the decision and state for the next reading.
"""
function decide(headroom::Integer, reusable::Integer, swapping::Bool, memory::NamedTuple, now::Integer, limits::Limits;
                compiling::Bool = false, live::Integer = 0)::NamedTuple
    free = collector_headroom(headroom, reusable, swapping)
    step = bounded_step(free, limits; ceiling = step_ceiling(limits, live, compiling))
    largest = max(memory.largest, step)
    fruitless = headroom < limits.pressure ? memory.fruitless : 0
    release_due(headroom, memory, now, limits) &&
        return (; step, wanted = :release, memory = (; memory.released, largest = step, fruitless))
    tolerated = compiling ? min(free, max(2step, limits.smallest)) : free
    !iszero(largest) && largest > tolerated && return (; step, wanted = :collect, memory = (; memory.released, largest = step, fruitless))
    return (; step, wanted = :none, memory = (; memory.released, largest, fruitless))
end

"""Ignore a reading: the default `report` of a turn."""
discard(::NamedTuple)::Nothing = nothing

"""Subtract the guard's reserve from the host's `available` bytes. Apply each cgroup limit."""
function kernel_headroom(mount::AbstractString, group::AbstractString, available::Integer, limits::Limits)::Integer
    # Without a v2 path, retain libuv's cgroup v1 bound.
    process_available = Sys.islinux() && isempty(group) ? Int(Sys.free_memory()) : typemax(Int)
    return free_bytes(mount, group, above_guard(available, Sys.total_physical_memory(), limits; process_available))
end

"""Run `action`, which returns a count of bytes; return the count with the seconds it took."""
function timed_bytes(action::Action, clock::Clock)::NamedTuple where {Action, Clock}
    started = clock()
    bytes = action()::Integer
    return (; bytes, seconds = (clock() - started) / 1_000_000_000)
end

"""
Read free memory and store the collector step.
`reusable` gives the bytes the process holds and will reuse, from its live heap (`ReusableReader`).
Try `trim` first when the box swaps or a release is due.
A trim before a release waits only `TRIM_GAP`, and leaves the back-off of the trims for swapping alone.
Read memory again after a trim.
Execute the action from `decide` and pass the reading to `report`.
Return the state for the next turn.
"""
function turn!(mount::AbstractString, group::AbstractString, set_increment::Setter, release::Release, memory::NamedTuple,
               limits::Limits; reusable::Reusable, trim::Trim = trim_host_memory,
               report::Report = discard, read_host::Host = host_memory,
               read_live::Live = () -> ccall(:jl_gc_live_bytes, Int64, ()),
               count_compiling::CountCompiling = compiling_tasks,
               clock::Clock = time_ns)::NamedTuple where {Setter, Release, Report, Reusable, Trim, Host, Live, CountCompiling, Clock}
    live = read_live()::Integer
    held = reusable(live)::Int
    started = clock()
    host = read_host()
    now = clock()
    swap = swap_reading(memory, host.swapped, started, now)
    compile = compile_reading(memory, count_compiling()::Integer, now)
    headroom = kernel_headroom(mount, group, host.available, limits)
    trimmed = get(memory, :trimmed, memory.released)
    fruitless_trims = get(memory, :fruitless_trims, 0)
    returned = freed = nothing
    releasing = release_due(headroom, memory, now, limits)
    gap = releasing ? TRIM_GAP : release_gap(fruitless_trims)
    if trim_due(held, swap.swapping || releasing, trimmed, now, limits; gap)
        trim_step = bounded_step(collector_headroom(headroom, held, swap.swapping), limits; ceiling = step_ceiling(limits, live, compile.compiling))
        set_increment(trim_step)
        # A collection during the trim can use this increment.
        memory = (; memory..., largest = max(memory.largest, trim_step))
        returned = timed_bytes(trim, clock)
        trimmed = clock()
        releasing || (fruitless_trims = count_fruitless(fruitless_trims, returned.bytes))
        live = read_live()::Integer
        held = reusable(live)::Int
        host = read_host()
        now = clock()
        # Take the rate since the last turn: over a short trim alone, a few pages would count as a burst.
        swap = swap_reading((; memory..., swap.swapped_at), host.swapped, trimmed, now)
        # Keep the turn's earlier override and its last observed compile. Debounce against the preceding turn.
        compile = compile_reading((; memory..., compile.compiling, compile.compiled_at), count_compiling()::Integer, now)
        headroom = kernel_headroom(mount, group, host.available, limits)
    end
    previous_largest = memory.largest
    (; step, wanted, memory) = decide(headroom, held, swap.swapping, memory, now, limits; compile.compiling, live)
    set_increment(step)
    if wanted === :collect || (wanted === :release && previous_largest > step)
        collect_for_target()
    end
    if wanted === :release
        freed = timed_bytes(release, clock)
        fruitless = count_fruitless(memory.fruitless, freed.bytes)
        trimmed = clock()
        memory = (; memory..., released = trimmed, fruitless)
    end
    report((; at = now, free = headroom + held, reusable = held, live = Int(live), swap.swapping, compile.compiling, step, wanted, returned, freed))
    return (; memory..., compile..., swap.swapped, swap.read_at, swap.swapped_at, trimmed, fruitless_trims)
end

const HEARTBEAT = 30.0  # seconds between log lines while nothing changes
const LOG_LIMIT = 4 * 2^20  # a longer log keeps its last LOG_KEEP bytes at the next job
const LOG_KEEP = 2^20
"""The governor log path set by the daemon before serving requests."""
const LOG_PATH = Ref{Union{Nothing, String}}(nothing)

"""The log of a job's decisions: one line per change between a zero and a positive step, per collection, release or trim, and per `HEARTBEAT`."""
mutable struct DecisionLog{Stream <: IO}
    stream::Stream
    path::String
    zero_step::Union{Nothing, Bool}
    logged_at::Union{Nothing, Int}
    failed::Bool
end

"""Start a decision log for `stream` at `path`."""
DecisionLog(stream::IO, path::AbstractString)::DecisionLog = DecisionLog(stream, path, nothing, nothing, false)

"""Return the result of `action`. Report filesystem errors to the client and return nothing."""
function try_log_io(action::Action, path::AbstractString) where {Action}
    try
        return action()
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        println(stderr, "warmd: governor log ", path, ": ", sprint(showerror, problem))
        return nothing
    end
end

"""Write and flush a line. Stop writing to the file for this job after an I/O failure."""
function append_log!(log::DecisionLog, line::AbstractString)::Nothing
    log.failed && return nothing
    written = try_log_io(log.path) do
        write(log.stream, line, '\n') == ncodeunits(line) + 1 || throw(Base.IOError("short log write", Base.UV_EIO))
        flush(log.stream)
        return true
    end
    log.failed = written === nothing
    return nothing
end

"""`bytes` in GiB with two decimals."""
gib_text(bytes::Integer)::String = string(round(bytes / GIB; digits = 2), "GiB")

"""What the action `name` gave back and how long it took, or `""` when it did not run."""
action_text(name::AbstractString, result::NamedTuple)::String =
    string(" ", name, "=", gib_text(result.bytes), " ", name, "_time=", round(result.seconds; digits = 2), "s")
action_text(::AbstractString, ::Nothing)::String = ""

"""
Read the collector's cumulative counts.
`stop_ns` measures total time spent waiting for threads to reach a safepoint.
`longest_stop_ns` measures the process's longest safepoint wait.
`paused_ns` measures collection work after the threads stop.
`mark_ns` and `sweep_ns` measure parts of that work.
`page_walk_ns` measures the part of sweeping spent on pool pages.
"""
function collector_counts()::NamedTuple
    counts = Base.gc_num()
    return (; collections = counts.pause, paused_ns = counts.total_time, allocated_bytes = Base.gc_total_bytes(counts),
            stop_ns = counts.total_time_to_safepoint, longest_stop_ns = counts.max_time_to_safepoint, mark_ns = counts.total_mark_time, sweep_ns = counts.total_sweep_time,
            page_walk_ns = counts.total_sweep_page_walk_time)
end

"""Format the collector's cumulative counts."""
collector_text(counts::NamedTuple = collector_counts())::String = join(" $name=$count" for (name, count) in pairs(counts))

"""The log line of `reading`, tagged `why`, at the wall-clock `time` (Unix seconds), with the collector's `counts`."""
function decision_line(time::Real, why::Symbol, reading::NamedTuple, counts::NamedTuple)::String
    return string(clock_text(time), " ", why, " step=", gib_text(reading.step), " free=", gib_text(reading.free),
                  " reusable=", gib_text(reading.reusable), " live=", gib_text(reading.live), " swap=", reading.swapping ? "yes" : "no",
                  " compile_override=", reading.compiling ? "yes" : "no",
                  " act=", reading.wanted, collector_text(counts), action_text("trim", reading.returned), action_text("release", reading.freed))
end

"""Write the line for `reading` when it changes the class of the step, calls for a collection, release or trim, or `HEARTBEAT` passed."""
function record!(log::DecisionLog, reading::NamedTuple; time::Real = Base.time())::Nothing
    log.failed && return nothing
    zero_step = iszero(reading.step)
    why = if log.zero_step === nothing
        :first
    elseif reading.wanted !== :none
        reading.wanted
    elseif reading.returned !== nothing
        :trim
    elseif zero_step != log.zero_step
        zero_step ? :zero : :step
    elseif (reading.at - log.logged_at) / 1e9 >= HEARTBEAT
        :beat
    else
        return nothing
    end
    append_log!(log, decision_line(time, why, reading, collector_counts()))
    log.zero_step, log.logged_at = zero_step, reading.at
    return nothing
end

"""Replace an oversized log with the complete lines in its last `LOG_KEEP` bytes."""
function trim_log(path::AbstractString)::Nothing
    metadata = stat(path)
    metadata.size > LOG_LIMIT || return nothing
    tail = open(path) do stream
        seek(stream, metadata.size - LOG_KEEP - 1)
        read(stream, UInt8) == UInt8('\n') || readline(stream)
        return read(stream, String)
    end
    mktemp(dirname(path)) do temporary, stream
        write(stream, tail) == ncodeunits(tail) || throw(Base.IOError("short log write", Base.UV_EIO))
        close(stream)
        chmod(temporary, filemode(metadata) & 0o777)
        Base.rename(temporary, path)
    end
    return nothing
end

"""What a governor knows before its first reading."""
fresh_memory()::NamedTuple = (released = nothing, largest = 0, fruitless = 0)

"""Take a turn each time `timer` fires, until it closes; restore Julia's default target then."""
function govern(timer::Timer, mount::AbstractString, group::AbstractString, set_increment::Setter, release::Release,
                limits::Limits; report::Report = discard)::Nothing where {Setter, Release, Report}
    memory = fresh_memory()
    reusable = host_reader(MALLINFO2())
    try
        while isopen(timer)
            memory = turn!(mount, group, set_increment, release, memory, limits; report, reusable)
            try
                wait(timer)
            catch problem
                problem isa EOFError || rethrow()  # `wait` throws it for a closed timer
            end
        end
    finally
        set_increment(0)
        collect_for_target()
    end
end

"""
Govern this process's collector from the host's memory until `timer` closes. A Julia without the option throws.
`start` has the time and the collector's counts from before the job.
"""
function govern_host(timer::Timer, limits::Limits, start::NamedTuple)::Nothing
    store_increment!(0)
    mount, group = "/sys/fs/cgroup", isfile("/proc/self/cgroup") ? cgroup_path(read("/proc/self/cgroup", String)) : ""
    path = LOG_PATH[]
    path === nothing && return govern(timer, mount, group, store_increment!, release_host_memory, limits)
    stream = try_log_io(path) do
        if isfile(path)
            trim_log(path)
        elseif ispath(path)
            throw(Base.IOError("expected a regular log file", Base.UV_EINVAL))
        end
        return open(path, "a")
    end
    stream === nothing && return govern(timer, mount, group, store_increment!, release_host_memory, limits)
    log = DecisionLog(stream, path)
    try
        append_log!(log, string(Libc.strftime("%F %T", start.time), " job start reserve=", gib_text(limits.reserve),
                               " smallest=", gib_text(limits.smallest), " largest=", gib_text(limits.largest),
                               " pressure=", gib_text(limits.pressure), " guard_share=", limits.guard_share,
                               " collection_limit=", gib_text(collection_limit()), collector_text(start.counts)))
        govern(timer, mount, group, store_increment!, release_host_memory, limits; report = Base.Fix1(record!, log))
    finally
        try
            append_log!(log, clock_text(time()) * " job end" * collector_text())
        finally
            try_log_io(() -> close(stream), path)
        end
    end
    return nothing
end

"""
Return the exit code of `job`, with `governor` running beside it on the interactive thread until the job ends.
A failed governor turns exit code 0 into 1; a failure of the job's own keeps its code or its exception.
Run the job directly when both opt-out limits are zero.
"""
function governed(job::Job, governor::Governing = govern_host)::Int where {Job, Governing}
    limits = LIMITS[]
    disabled(limits) && return job()::Int
    timer = Timer(INTERVAL; interval = INTERVAL)
    start = (; time = time(), counts = collector_counts())
    task = errormonitor(Threads.@spawn :interactive governor(timer, limits, start))
    code, failed = 0, false
    try
        code = job()::Int
    finally
        close(timer)
        failed = !succeeded(task)
        failed && println(stderr, "warmd: the run fails: the collector governor failed")
    end
    return failed && iszero(code) ? 1 : code
end

"""
Share of the daemon's memory budget it may keep live between runs.
Repeated edits can accumulate compiler state and increase collection time.
"""
const KEPT_SHARE = 0.2

"""Read the collector's live-byte count before adding allocations since the last collection."""
last_live_heap_bytes()::Integer = ccall(:jl_gc_live_bytes, Int64, ())

"""Live bytes that this daemon's first run left, or `nothing` before the second run. A new process would keep as much again."""
const FIRST_KEPT = Ref{Union{Nothing, Int}}(nothing)

"""
Return a restart reason if a full collection leaves the live heap over the threshold.
The threshold is `KEPT_SHARE` of `budget`, or twice what the first run left if that is more, up to half of `budget`.
Read the last collection's live-byte count first.
Run a full collection when that count exceeds the threshold.
"""
function kept_memory_problem(budget::Integer = collection_limit(); live::Live = last_live_heap_bytes,
                             collect_all::Collect = () -> GC.gc(true))::Union{Nothing, String} where {Live, Collect}
    first_kept = @something FIRST_KEPT[] (FIRST_KEPT[] = live())
    allowed = clamp(2 * first_kept, KEPT_SHARE * budget, budget / 2)
    live() <= allowed && return nothing
    collect_all()
    kept = live()
    kept <= allowed && return nothing
    return "earlier runs left $(gib_text(kept)) of live memory, over the $(gib_text(round(Int, allowed))) allowed under a memory budget of $(gib_text(budget))"
end

"""Wait for `task`; return whether it ended without an exception."""
function succeeded(task::Task)::Bool
    try
        wait(task)
    catch problem
        problem isa TaskFailedException || rethrow()
        return false
    end
    return true
end

end
