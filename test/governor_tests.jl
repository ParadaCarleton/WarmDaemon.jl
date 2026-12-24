using Test
using WarmDaemon: WarmDaemon as W

const G = W.Governor
const gib = G.GIB
const second = 10^9
const defaults = G.Limits()

@testset "the collector step follows free memory, or is Julia's default" begin
    """Find the step without heap or swap constraints."""
    step(free::Integer)::Int = G.bounded_step(free, typemax(Int), false, defaults)
    @test step(-gib) == 0
    @test step(2gib) == 0
    @test step(4gib - 2) == 0  # a step under 1 GiB
    @test step(4gib) == gib
    @test step(7gib) == 5gib ÷ 2
    @test step(10gib) == 4gib
    @test step(100gib) == 4gib
    @test step(big(4gib)) == gib
    @test step(typemin(Int)) == 0
end

@testset "a repository's limits replace the defaults" begin
    @test G.bounded_step(20gib, typemax(Int), false, G.Limits(; largest = 8gib)) == 8gib
    @test G.bounded_step(20gib, typemax(Int), false, G.Limits(; largest = 0)) == 0
    @test G.bounded_step(4gib, typemax(Int), false, G.Limits(; reserve = 0, smallest = 0)) == 2gib
    @test !G.release_due(0, nothing, 0, G.Limits(; pressure = 0))
    @test G.release_due(-gib, nothing, 0, G.Limits(; pressure = 0))
    @test_throws MethodError G.Limits(; largets = 8gib)
    @test_throws ArgumentError G.Limits(; reserve = -1)
    @test_throws ArgumentError G.Limits(; smallest = -1)
    @test_throws ArgumentError G.Limits(; largest = -1)
    @test_throws ArgumentError G.Limits(; pressure = -1)
    @test G.LIMITS[] == defaults
end

@testset "a repository can switch the governor off" begin
    off = G.Limits(; largest = 0, pressure = 0)
    memory = G.fresh_memory()
    samples = ((free = 100gib, swapping = false), (free = 10gib, swapping = false),
               (free = 0, swapping = false), (free = -gib, swapping = false),
               (free = 100gib, swapping = true))
    for sample in samples
        reading = G.decide(sample.free, typemax(Int), sample.swapping, memory, 100 * second, off)
        @test reading.step == 0
        @test reading.wanted === :none
        memory = reading.memory
    end
end

@testset "a reading releases under pressure and collects when a past step no longer fits" begin
    """Make a free-memory sample in bytes at `at` seconds."""
    sample(free::Integer, at::Integer)::NamedTuple = (; free, at)
    """Record the action and step for each free-memory sample."""
    function readings(memory::NamedTuple, samples::NamedTuple...)::Tuple
        return map(samples) do sample
            now = sample.at * second
            reading = G.decide(sample.free, typemax(Int), false, memory, now, defaults)
            memory = reading.wanted === :release ? (; reading.memory..., released = now) : reading.memory
            (; reading.step, reading.wanted)
        end
    end
    """The expected step and action."""
    outcome(step::Integer, wanted::Symbol)::NamedTuple = (; step, wanted)
    start = G.fresh_memory()
    @test readings(start, sample(10gib, 0), sample(5gib, 1), sample(3gib, 2), sample(3gib, 3)) ==
          (outcome(4gib, :none), outcome(3gib ÷ 2, :none), outcome(0, :collect), outcome(0, :none))
    @test readings(start, sample(4gib, 0), sample(4gib - 1, 1)) == (outcome(gib, :none), outcome(0, :none))
    # Release once per gap, also under a limit set below the usage; collect after a recovery inside the gap.
    @test readings(start, sample(gib - 1, 20), sample(gib - 1, 21), sample(-gib, 22),
                   sample(10gib, 23), sample(3gib, 24), sample(-gib, 31)) ==
          (outcome(0, :release), outcome(0, :none), outcome(0, :none),
           outcome(4gib, :none), outcome(0, :collect), outcome(0, :release))
    @test !G.release_due(gib, nothing, 0, defaults)
    past_step = (; released = nothing, largest = 4gib, fruitless = 0)
    at_hint = G.decide(10gib, 0, false, past_step, 0, defaults)
    @test (at_hint.step, at_hint.wanted, at_hint.memory.largest) == (0, :collect, 0)
    @test G.decide(10gib, 0, false, at_hint.memory, second, defaults).wanted === :none
    smallest_step = G.decide(4gib, gib, false, start, 0, defaults)
    @test smallest_step.step == gib
    at_hint = G.decide(10gib, 0, false, smallest_step.memory, second, defaults)
    @test (at_hint.step, at_hint.wanted, at_hint.memory.largest) == (0, :collect, 0)
    below_hint = G.decide(10gib, 2gib, false, past_step, 0, defaults)
    @test (below_hint.step, below_hint.wanted, below_hint.memory.largest) == (2gib, :collect, 2gib)
    near_hint = G.decide(10gib, 3gib, false, past_step, 0, defaults)  # 1 GiB past the room: no collection
    @test (near_hint.step, near_hint.wanted, near_hint.memory.largest) == (3gib, :none, 4gib)
    during_swap = G.decide(10gib, typemax(Int), true, past_step, 0, defaults)
    @test (during_swap.step, during_swap.wanted) == (0, :collect)
end

@testset "setting the collector limit preserves the heap hint and allows an explicit full sweep" begin
    script = """
    using Test
    using WarmDaemon: Governor as G
    hint = Base.JLOptions().heap_size_hint
    @test hint == 768 * 2^20
    @test G.set_collection_limit!(3 * G.GIB) == G.collection_limit() == 3 * G.GIB
    @test Base.JLOptions().heap_size_hint == hint
    @test_throws ArgumentError G.set_collection_limit!(0)
    @test ccall(:jl_gc_live_bytes, Int64, ()) < G.GIB
    before = Base.gc_num().full_sweep
    GC.gc(true)
    @test Base.gc_num().full_sweep > before
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --heap-size-hint=768M -e $script`
    @test success(command)
end

@testset "the step stops at the heap hint and while the box swaps" begin
    """Find the step with ample free memory."""
    step(room::Integer, swapping::Bool)::Int = G.bounded_step(10gib, room, swapping, defaults)
    @test step(typemax(Int), false) == 4gib
    @test step(2gib, false) == 2gib
    @test step(gib - 1, false) == 0
    @test step(-gib, false) == 0
    @test step(typemax(Int), true) == 0
    @test G.heap_room(0, 5gib) == typemax(Int)
    @test G.heap_room(UInt64(19gib), Int64(17gib)) == 2gib
    @test G.heap_room(UInt64(19gib), Int64(21gib)) == -2gib
    @test G.swapped_pages("pswpin 7\npswpout 42\n") == 42
    @test_throws ErrorException G.swapped_pages("pswpin 7\n")
    """Check whether each sample reads as swapping."""
    function swapping(samples::NamedTuple...)::Tuple
        memory = G.fresh_memory()
        return map(samples) do sample
            reading = G.swap_reading(memory, sample.swapped * 2^20, sample.started * second, sample.finished * second)
            memory = (; memory..., reading.swapped, reading.read_at, reading.swapped_at)
            reading.swapping
        end
    end
    """Make a sample with MiB swapped and times in seconds."""
    at(swapped::Integer, started::Integer, finished::Integer = started)::NamedTuple = (; swapped, started, finished)
    # A burst counts and holds for `SWAP_HOLD`; `SWAP_RATE` or slower does not, however late the reading.
    @test swapping(at(1, 0), at(17, 1), at(40, 2), at(40, 11), at(40, 12), at(60, 13), at(80, 30), at(144, 34)) ==
          (false, false, true, true, false, true, false, false)
    # A pause inside a read, then a quick next one: each spans from the last read's start, so idle swap-outs stay slow.
    @test swapping(at(0, 0), at(80, 1, 5), at(84, 6)) == (false, false, false)
end

@testset "the host's memory reads within the machine's" begin
    host = G.host_memory()
    @test 0 < host.available <= Sys.total_physical_memory()
    @test host.swapped >= 0
    if Sys.isapple()
        statistics = G.mac_statistics()
        # Each page count lies within the machine's pages; a shifted struct field would not.
        pages = Sys.total_physical_memory() ÷ ccall(:getpagesize, Cint, ())
        @test all(count -> count <= pages, (statistics.free_count, statistics.wire_count, statistics.external_page_count))
        @test statistics.speculative_count <= statistics.free_count
    elseif Sys.islinux()
        # On a memory-limited worker, the host sample must not be constrained by the worker's cgroup.
        before = Sys.free_physical_memory()
        available = G.host_memory().available
        after = Sys.free_physical_memory()
        @test min(before, after) - min(gib, min(before, after)) <= available <= max(before, after) + gib
    end
end

@testset "macOS counts speculative pages once" begin
    statistics = (free_count = 40, external_page_count = 31, purgeable_count = 3, speculative_count = 27, swapouts = 8)
    @test G.mac_memory(statistics, 16384) == (available = 47 * 16384, swapped = 8 * 16384)
end

@testset "the governor's forced collection replaces a stale target" begin
    # A process of its own: the test sets the collector's options.
    script = """
    using WarmDaemon: Governor as G
    pauses() = (before = Base.gc_num().pause;
        foreach(_ -> Base.donotdelete(Memory{UInt8}(undef, 8 * 2^20)), 1:1536);
        Base.gc_num().pause - before)
    G.store_increment!(64 * G.GIB)
    GC.gc(true)  # installs a target 64 GiB past the heap
    G.store_increment!(0)
    G.collect_for_target()
    print(pauses())
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    @test parse(Int, readchomp(command)) > 0
end

@testset "free memory is the tightest limit among a cgroup and its ancestors" begin
    """Write one level of a cgroup fixture."""
    function level!(dir::AbstractString; high::Union{AbstractString, Integer} = "max",
        max::Union{AbstractString, Integer} = "max", current::Integer = 0, inactive::Integer = 0,
        dirty::Integer = 0, writeback::Integer = 0)::Nothing
        mkpath(dir)
        for (filename, contents) in (("memory.high", high), ("memory.max", max), ("memory.current", current))
            write(joinpath(dir, filename), string(contents, '\n'))
        end
        write(joinpath(dir, "memory.stat"), "anon 5\ninactive_file $inactive\nfile_dirty $dirty\nfile_writeback $writeback\n")
        return nothing
    end
    mktempdir() do mount
        leaf = joinpath(mount, "slice", "unit")
        level!(joinpath(mount, "slice"); high = 1000, current = 700, inactive = 100)
        level!(leaf; current = 500)  # no limit of its own
        @test G.free_bytes(SubString(mount), SubString("/slice/unit"), Int32(10_000)) == 400
        @test G.free_bytes(mount, "/slice/unit", 300) == 300  # the machine holds less
        level!(leaf; high = 900, max = 600, current = 500)
        @test G.free_bytes(mount, "/slice/unit", 10_000) == 100
        level!(leaf; high = 200, current = 500)  # a squeeze: the limit sits under the usage
        @test G.free_bytes(mount, "/slice/unit", 10_000) == -300
        level!(leaf; high = 600, current = 500, inactive = 800)
        @test G.free_bytes(mount, "/slice/unit", 10_000) == 100
        @test G.free_bytes(mount, "", 10_000) == 10_000  # no cgroup v2
        level!(joinpath(mount, "slice"); high = 18gib, current = 18gib, inactive = 7gib)
        level!(leaf; current = 18gib)
        free = G.free_bytes(mount, "/slice/unit", 10gib)
        @test free == 7gib
        @test G.bounded_step(free, typemax(Int), false, defaults) == 5gib ÷ 2
        level!(joinpath(mount, "slice"); high = 18gib, current = 18gib, inactive = 7gib, dirty = 5gib, writeback = 2gib)
        @test G.free_bytes(mount, "/slice/unit", 10gib) == 0
    end
    @test G.cgroup_path("0::/a/b\n") == "/a/b"
    @test G.cgroup_path("12:memory:/a\n") == ""
end

@testset "the guard's share of RAM does not count as free" begin
    @test G.above_guard(10gib, 32gib, G.Limits(; guard_share = 0.25)) == 2gib
    @test G.above_guard(3gib, 32gib, G.Limits(; guard_share = 0.25)) == -5gib
    @test G.above_guard(3gib, 32gib, G.Limits(; guard_share = 0)) == 3gib
    previous = G.LIMITS[]
    try
        G.LIMITS[] = G.Limits(; guard_share = Float16(0.125))
        @test G.LIMITS[].guard_share === Float16(0.125)
        @test G.above_guard(6gib, 32gib, G.LIMITS[]) == 2gib
    finally
        G.LIMITS[] = previous
    end
    total = 32gib
    guard = round(Int, defaults.guard_share * total)
    free_at_step = G.above_guard(guard + 4gib, total, defaults)
    @test G.bounded_step(free_at_step, typemax(Int), false, defaults) == gib
    @test G.bounded_step(free_at_step - 1, typemax(Int), false, defaults) == 0
    free_at_release = G.above_guard(guard + gib, total, defaults)
    @test !G.release_due(free_at_release, nothing, 0, defaults)
    @test G.release_due(free_at_release - 1, nothing, 0, defaults)
    @test !G.release_due(free_at_release - 1, 0, second, defaults)
    @test_throws ArgumentError G.Limits(; guard_share = -0.1)
    @test_throws ArgumentError G.Limits(; guard_share = 1.1)
end

@testset "the cgroup fallback bounds host headroom after the guard reserve" begin
    limits = G.Limits(; guard_share = 0.125)
    @test G.above_guard(16gib, 32gib, limits; process_available = 5gib) == 5gib
    @test G.above_guard(6gib, 32gib, limits; process_available = 5gib) == 2gib
end

@testset "a turn counts free memory from the guard's share" begin
    mktempdir() do mount
        readings = NamedTuple[]
        G.turn!(mount, "", Returns(nothing), Returns(0), G.fresh_memory(), G.Limits(; guard_share = 1);
                report = Base.Fix1(push!, readings), reusable = Returns(0))
        all_guarded = only(readings)
        @test all_guarded.free <= 0 && all_guarded.step == 0 && all_guarded.wanted === :release
    end
end

@testset "a failed governor removes its collector override" begin
    mktempdir() do mount
        write(joinpath(mount, "memory.max"), "1000\n")
        write(joinpath(mount, "memory.current"), "1\n")
        write(joinpath(mount, "memory.stat"), "anon 5\n")
        writes = [defaults.largest]
        timer = Timer(G.INTERVAL; interval = G.INTERVAL)
        @test_throws ErrorException G.govern(timer, mount, "", Base.Fix1(push!, writes), () -> nothing, defaults)
        close(timer)
        @test writes == [defaults.largest, 0]
    end
end

@testset "a turn under pressure stores the default step and releases" begin
    mktempdir() do mount
        write(joinpath(mount, "memory.max"), "1000\n")
        write(joinpath(mount, "memory.current"), "5000\n")
        write(joinpath(mount, "memory.stat"), "inactive_file 0\n")
        writes, releases = Int[], Ref(0)
        release_finished = Ref(UInt64(0))
        readings = NamedTuple[]
        report = Base.Fix1(push!, readings)
        """Record when the release finishes. Report zero freed bytes."""
        function release()::Int
            releases[] += 1
            release_finished[] = time_ns()
            return 0
        end
        first_turn = G.turn!(mount, "", Base.Fix1(push!, writes), release, G.fresh_memory(), defaults; report, reusable = Returns(0))
        @test first_turn.released >= release_finished[]
        G.turn!(mount, "", Base.Fix1(push!, writes), release, first_turn, defaults; report, reusable = Returns(0))
        @test writes == [0, 0]
        @test releases[] == 1  # the second turn falls within the gap
        @test length(readings) == 2
        reading = first(readings)
        @test reading.step == 0 && reading.wanted === :release && reading.free < 0 && !reading.swapping
        @test Set(keys(reading)) == Set((:at, :free, :reusable, :room, :live, :swapping, :step, :wanted))
        @test last(readings).wanted === :none
    end
end

@testset "releases that free nothing back off, and a release that frees memory ends the backoff" begin
    mktempdir() do mount
        write(joinpath(mount, "memory.max"), "1000\n")
        write(joinpath(mount, "memory.current"), "5000\n")
        write(joinpath(mount, "memory.stat"), "inactive_file 0\n")
        @test G.release_gap.(0:6) == [10, 20, 40, 80, 160, 160, 160]
        @test G.release_gap(big(5)) === G.release_gap(5)
        # Five fruitless releases double the gap each time: the next falls due only after the doubled gap.
        decision = G.decide(-gib, typemax(Int), false, G.fresh_memory(), 0, defaults)
        @test decision.wanted === :release && decision.memory.fruitless == 0
        @test decision.memory.released === nothing
        for fruitless in 0:5
            later = (; released = 0, largest = 0, fruitless)
            gap = G.release_gap(fruitless)
            @test G.decide(-gib, typemax(Int), false, later, (gap - 1) * second, defaults).wanted !== :release
            @test G.decide(-gib, typemax(Int), false, later, (gap + 1) * second, defaults).wanted === :release
        end
        """Run one turn with a release that reports `freed_bytes`."""
        run_turn(memory::NamedTuple, freed_bytes::Integer)::NamedTuple =
            G.turn!(mount, "", Returns(nothing), Returns(freed_bytes), memory, defaults; reusable = Returns(0))
        first_turn = run_turn(G.fresh_memory(), Int32(0))
        @test first_turn.fruitless == 1
        @test run_turn((; first_turn..., released = nothing), 0).fruitless == 2
        @test run_turn((; first_turn..., released = nothing), G.FRUITLESS_BYTES).fruitless == 0
        @test run_turn((; first_turn..., released = nothing, fruitless = G.MAX_BACKOFF), 0).fruitless == G.MAX_BACKOFF
    end
end

@testset "a recovery clears the backoff before the next pressure episode" begin
    backed_off = (; released = 0, largest = 0, fruitless = G.MAX_BACKOFF)
    held_room = 10gib
    still_low = G.decide(held_room, typemax(Int), false, backed_off, 5second, defaults; headroom = gib - 1)
    @test still_low.memory.fruitless == G.MAX_BACKOFF
    recovered = G.decide(held_room, typemax(Int), false, still_low.memory, 6second, defaults; headroom = gib)
    @test recovered.memory.fruitless == 0
    @test G.decide(held_room, typemax(Int), false, recovered.memory, 9second, defaults; headroom = 0).wanted !== :release
    @test G.decide(held_room, typemax(Int), false, recovered.memory, 11second, defaults; headroom = 0).wanted === :release
end

@testset "a release counts only a drop in resident memory" begin
    @test G.resident_bytes() > 0
    unchanged = [gib, gib]
    @test G.release_host_memory(() -> popfirst!(unchanged)) == 0
    larger = [gib, 2gib]
    @test G.release_host_memory(() -> popfirst!(larger)) == 0
    smaller = [2gib, gib]
    @test G.release_host_memory(() -> popfirst!(smaller)) == gib
end

@testset "reusable memory is glibc's free lists and Julia's empty cells, at most what stays resident past the live heap" begin
    @test G.reusable_bytes(4gib, 3gib, 12gib, gib) == 7gib
    @test G.reusable_bytes(4gib, 3gib, 6gib, gib) == 5gib  # a trim left glibc counting bytes it gave back
    @test G.reusable_bytes(4gib, 3gib, gib, 2gib) == 0
    @test G.reusable_bytes(0, -gib, 12gib, gib) == 0  # a sweep's page counts can trail the live bytes
    if Sys.islinux()
        GC.gc()
        live = Int(ccall(:jl_gc_live_bytes, Int64, ()))
        @test G.glibc_free_bytes() >= 0
        @test G.resident_bytes() > live
        @test 0 <= G.host_reusable_bytes(live) <= G.resident_bytes() - live
        # Keeping one small object in four leaves the other cells of their pages empty, and the page counts show it.
        made = [Ref(index) for index in 1:2^22]
        kept = made[1:4:end]
        made = nothing
        GC.gc()
        @test G.pool_free_bytes() > 2^20 * 2sizeof(Int)
        @test length(kept) == 2^20
    end
end

@testset "a turn steps by memory the process will reuse, and releases by the kernel's headroom" begin
    mktempdir() do mount
        write(joinpath(mount, "memory.max"), string(10gib, "\n"))
        write(joinpath(mount, "memory.current"), string(10gib - gib ÷ 2, "\n"))
        write(joinpath(mount, "memory.stat"), "inactive_file 0\n")
        limits = G.Limits(; guard_share = 0, heap_cap = false)
        readings = NamedTuple[]
        G.turn!(mount, "", Returns(nothing), Returns(0), G.fresh_memory(), limits;
                report = Base.Fix1(push!, readings), reusable = Returns(6gib))
        reading = only(readings)
        @test reading.reusable == 6gib && reading.free == gib ÷ 2 + 6gib
        @test reading.step == (gib ÷ 2 + 6gib - limits.reserve) ÷ 2
        @test reading.wanted === :release  # half a GiB of headroom is below the pressure line
        empty!(readings)
        G.turn!(mount, "", Returns(nothing), Returns(0), G.fresh_memory(), limits;
                report = Base.Fix1(push!, readings), reusable = Returns(0))
        @test only(readings).step == 0
    end
end

@testset "the collector step is governed while a job runs, and only then" begin
    step() = Base.JLOptions().heap_target_increment
    G.LIMITS[] = G.Limits(; reserve = 0, smallest = 0, largest = 3, guard_share = 0)
    try
        # A swap burst holds the step at 0 for `SWAP_HOLD`, so the job waits past it.
        @test G.governed(() -> timedwait(() -> step() == 3, 30) === :ok ? 0 : 2) == 0
        @test step() == 0
        sleep(3G.INTERVAL)
        @test step() == 0
        @test_throws ErrorException G.governed(() -> error("the job failed"))
        @test step() == 0
    finally
        G.LIMITS[] = defaults
    end
end

@testset "a failed governor fails a passing job and keeps a failing job's own result" begin
    broken(::Timer, ::G.Limits) = error("the governor failed")
    @test G.governed(() -> 0, broken) == 1
    @test G.governed(() -> 7, broken) == 7
    @test_throws ArgumentError G.governed(() -> throw(ArgumentError("the job failed")), broken)
end

@testset "an opted-out job starts no governor" begin
    """Fail if the job starts the governor."""
    unexpected_governor(::Timer, ::G.Limits)::Union{} = error("the governor started")
    previous = G.LIMITS[]
    G.LIMITS[] = G.Limits(; largest = 0, pressure = 0)
    try
        @test G.governed(() -> 0, unexpected_governor) == 0
        @test G.governed(() -> 7, unexpected_governor) == 7
    finally
        G.LIMITS[] = previous
    end
end


@testset "the heap cap switch decides whether the room below the hint bounds the step" begin
    uncapped = G.Limits(; heap_cap = false)
    memory = (; released = nothing, largest = 4gib, fruitless = 0)
    capped = G.decide(10gib, 0, false, memory, 0, defaults)
    @test capped.step == 0 && capped.wanted === :collect
    reading = G.decide(10gib, 0, false, memory, 0, uncapped)
    @test reading.step == 4gib && reading.wanted === :none
    @test_throws MethodError G.Limits(; heap_cap = 1)
end

@testset "the decision log writes a line per change, collection, release and heartbeat" begin
    """Make a governor reading for the log."""
    function reading(; at::Integer = 0, step::Integer = 2gib, wanted::Symbol = :none,
                     swapping::Bool = false, room::Integer = 3gib)::NamedTuple
        return (; at, free = 5gib, reusable = 4gib, room, live = 18gib, swapping, step, wanted)
    end
    stream = IOBuffer()
    log = G.DecisionLog(stream, "governor.log")
    G.record!(log, reading(); time = 0)
    G.record!(log, reading(; at = 5second, step = 3gib); time = 5)  # same class, inside the heartbeat
    initial_line = only(readlines(seekstart(copy(stream))))
    @test occursin(" first step=2.0GiB free=5.0GiB reusable=4.0GiB room=3.0GiB live=18.0GiB swap=no act=none", initial_line)
    G.record!(log, reading(; at = 6second, step = 0, swapping = true); time = 6)
    G.record!(log, reading(; at = 7second, step = 0, swapping = true); time = 7)
    G.record!(log, reading(; at = 8second, step = 0, wanted = :collect, room = typemax(Int)); time = 8)
    G.record!(log, reading(; at = 9second, step = 1gib); time = 9)
    G.record!(log, reading(; at = 10second, step = 1gib, wanted = :release); time = 10)
    G.record!(log, reading(; at = 11second, step = 1gib); time = 11)
    G.record!(log, reading(; at = 11second + round(Int, G.HEARTBEAT * second), step = 1gib); time = 41)
    entries = readlines(seekstart(stream))
    kinds = [split(line, ' ')[2] for line in entries]
    @test kinds == ["first", "zero", "collect", "step", "release", "beat"]
    @test occursin("swap=yes", entries[2]) && occursin("room=none", entries[3])
end

@testset "the log trims to its last megabyte at a job's start" begin
    mktempdir() do directory
        path = joinpath(directory, "governor.log")
        write(path, "short\n")
        G.trim_log(path)
        @test read(path, String) == "short\n"
        line = "12:00:00 beat step=1.0GiB free=5.0GiB room=none live=1.0GiB swap=no act=none\n"
        write(path, repeat(line, G.LOG_LIMIT ÷ ncodeunits(line) + 10))
        G.trim_log(path)
        kept = read(path, String)
        @test filesize(path) <= G.LOG_KEEP && startswith(kept, "12:00:00 beat") && endswith(kept, "\n")
        exact_tail = repeat("end\n", G.LOG_KEEP ÷ 4)
        original = repeat("old\n", G.LOG_LIMIT ÷ 4) * exact_tail
        write(path, original)
        open(path) do reader
            G.trim_log(path)
            @test read(reader, String) == original
            @test read(path, String) == exact_tail
        end
    end
end

@testset "a governed job appends its start, decisions and end to governor.log" begin
    mktempdir() do directory
        previous_path = G.LOG_PATH[]
        G.LOG_PATH[] = joinpath(directory, "governor.log")
        G.LIMITS[] = G.Limits(; reserve = 0, smallest = 0, largest = 3, heap_cap = false)
        try
            @test G.governed(() -> (sleep(4G.INTERVAL); 0)) == 0
            @test G.governed(() -> (sleep(2G.INTERVAL); 0)) == 0
        finally
            G.LIMITS[] = defaults
            G.LOG_PATH[] = previous_path
        end
        lines = readlines(joinpath(directory, "governor.log"))
        @test count(contains(" job start "), lines) == 2 && count(contains(" job end"), lines) == 2
        @test all(contains("heap_cap=false"), filter(contains(" job start "), lines))
        @test any(contains(" first step="), lines)
    end
end
