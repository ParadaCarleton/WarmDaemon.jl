using Test
using WarmDaemon: WarmDaemon as W

const G = W.Governor
const gib = G.GIB
const second = 10^9
const defaults = G.Limits()

@testset "the collector step follows free memory, or is Julia's default" begin
    """Find the step without heap or swap constraints."""
    step(free::Integer)::Integer = G.bounded_step(free, defaults)
    @test step(-gib) == 0
    @test step(2gib) == 0
    @test step(3gib - 1) == 0  # the smallest step would eat into the reserve
    @test step(3gib) == gib
    @test step(4gib) == gib
    @test step(4gib + 2) == gib + 1
    @test step(7gib) == 5gib ÷ 2
    @test step(10gib) == 4gib
    @test step(100gib) == 4gib
    @test step(big(4gib)) === gib
    @test step(typemin(Int)) == 0
end

@testset "a repository's limits replace the defaults" begin
    @test G.bounded_step(20gib, G.Limits(; largest = 8gib)) == 8gib
    @test G.bounded_step(20gib, G.Limits(; largest = 0)) == 0
    @test G.bounded_step(20gib, G.Limits(; largest = gib - 1)) == 0  # no step lies between the limits
    @test G.bounded_step(3gib, G.Limits(; largest = gib)) == gib
    @test G.bounded_step(4gib, G.Limits(; reserve = 0, smallest = 0)) == 2gib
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
        reading = G.decide(sample.free, 0, sample.swapping, memory, 100 * second, off)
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
            reading = G.decide(sample.free, 0, false, memory, now, defaults)
            memory = reading.wanted === :release ? (; reading.memory..., released = now) : reading.memory
            (; reading.step, reading.wanted)
        end
    end
    """The expected step and action."""
    outcome(step::Integer, wanted::Symbol)::NamedTuple = (; step, wanted)
    start = G.fresh_memory()
    @test readings(start, sample(10gib, 0), sample(5gib, 1), sample(3gib - 1, 2), sample(3gib - 1, 3)) ==
          (outcome(4gib, :none), outcome(3gib ÷ 2, :none), outcome(0, :collect), outcome(0, :none))
    at_minimum = G.decide(3gib, 0, false, start, 0, defaults)
    @test at_minimum.step == gib && at_minimum.wanted === :none
    below_minimum = G.decide(3gib - 1, 0, false, at_minimum.memory, second, defaults)
    @test below_minimum.step == 0 && below_minimum.wanted === :none && below_minimum.memory.largest == gib
    @test readings(start, sample(10gib, 0), sample(3gib, 1), sample(3gib, 2)) ==
          (outcome(4gib, :none), outcome(gib, :collect), outcome(gib, :none))
    # Release once per gap, also under a limit set below the usage; collect after a recovery inside the gap.
    @test readings(start, sample(gib - 1, 20), sample(gib - 1, 21), sample(-gib, 22),
                   sample(10gib, 23), sample(3gib - 1, 24), sample(-gib, 31)) ==
          (outcome(0, :release), outcome(0, :none), outcome(0, :none),
           outcome(4gib, :none), outcome(0, :collect), outcome(0, :release))
    @test !G.release_due(gib, nothing, 0, defaults)
    past_step = (; released = nothing, largest = 4gib, fruitless = 0)
    @test G.decide(4gib, 0, false, past_step, 0, defaults) == (; step = gib, wanted = :none, memory = past_step)
    past_free = G.decide(4gib - 1, 0, false, past_step, 0, defaults)
    @test (past_free.step, past_free.wanted, past_free.memory.largest) == (gib, :collect, gib)
    @test G.decide(4gib - 1, 0, false, past_free.memory, second, defaults).wanted === :none
end

@testset "the collector's step is at most a third of the live heap while a job compiles" begin
    """Take turns `seconds` apart with `counts` compiling tasks. Return each turn's step and action."""
    function turns(counts::Integer...; seconds::Real = G.INTERVAL)::AbstractVector{<:NamedTuple}
        readings, tick = NamedTuple[], Ref(UInt64(0))
        mktempdir() do mount
            foldl(counts; init = G.fresh_memory()) do memory, tasks
                tick[] += round(UInt64, seconds * second)
                return G.turn!(mount, "/job", Returns(nothing), Returns(gib), memory, G.Limits(; guard_share = 0);
                               reusable = Returns(0), report = Base.Fix1(push!, readings), count_compiling = Returns(tasks),
                               read_host = Returns((available = 20gib, swapped = 0)), read_live = Returns(gib), clock = () -> tick[])
            end
        end
        return [(; reading.step, reading.wanted) for reading in readings]
    end
    governed = (; step = 4gib, wanted = :none)
    # A live heap of 1 GiB is small, so the step is Julia's own.
    dropped = (; step = 0, wanted = :collect)
    own = (; step = 0, wanted = :none)
    @test turns(0, 3, 0, 1, 0) == fill(governed, 5)  # one reading alone is a short compile
    @test turns(0, 3, 1, 2) == [governed, governed, dropped, own]
    @test turns(1, 1, 0, 1; seconds = G.COMPILE_HOLD / 2) == [governed, dropped, own, own]
    @test turns(1, 1, 0, 0; seconds = G.COMPILE_HOLD / 2) == [governed, dropped, own, governed]
    """The decision for a job that compiles with `free` bytes, a `live` heap and an earlier increment of `largest`."""
    compiled(free, live, largest = 0; limits = defaults) = G.decide(free, 0, false, (; released = nothing, largest, fruitless = 0), 0, limits; compiling = true, live)
    @test [compiled(20gib, live).step for live in (0, 3gib ÷ 2 - 3, 3gib ÷ 2, 3gib, 6gib, 12gib, 30gib)] == [0, 0, gib ÷ 2, gib, 2gib, 4gib, 4gib]
    @test compiled(5gib, 30gib).step == 3gib ÷ 2  # half the free memory above the reserve
    # Little free memory leaves the step to Julia, whether or not the job compiles.
    @test compiled(3gib - 1, 6gib).step == 0 && compiled(3gib, 6gib).step == gib
    @test compiled(20gib, 6gib; limits = G.Limits(; largest = 0)).step == 0
    # A live heap that shrinks lowers the step, and that alone collects nothing.
    @test compiled(20gib, 3gib, 2gib).wanted === :none && compiled(20gib, 3gib, 2gib + 1).wanted === :collect
    @test compiled(20gib, gib, gib).wanted === :none && compiled(20gib, gib, gib + 1).wanted === :collect
    @test compiled(3gib - 1, 6gib, gib).wanted === :none && compiled(3gib - 1, 6gib, 3gib).wanted === :collect
end

@testset "Julia's count of compiling tasks" begin
    # Where Julia has the counter, a generated function reads it from inside its own compile.
    if isdefined(Base, :compiling_task_count)
        script = """
        using WarmDaemon: Governor as G
        const counts = Int[]
        @generated inside(x) = (push!(counts, G.compiling_tasks()); :x)
        G.compiling_tasks(); inside(1)
        print(first(counts))
        """
        @test readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`) == "1"
    else
        @test G.compiling_tasks() == 0
    end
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

@testset "while the box swaps, the step counts only the memory that the kernel reports free" begin
    past_step = (; released = nothing, largest = 4gib, fruitless = 0)
    """Decide with 8 GiB reusable; return the step and action."""
    function decided(headroom::Integer, swapping::Bool)::NamedTuple
        (; step, wanted) = G.decide(headroom, 8gib, swapping, past_step, 0, defaults)
        return (; step, wanted)
    end
    @test decided(2gib, false) == (; step = 4gib, wanted = :none)
    # A small swap-out beside gigabytes of headroom leaves the step alone.
    @test decided(10gib, true) == (; step = 4gib, wanted = :none)
    @test decided(5gib, true) == (; step = 3gib ÷ 2, wanted = :none)
    # The past step no longer fits the headroom.
    @test decided(7gib ÷ 2, true) == (; step = gib, wanted = :collect)
    @test decided(3gib - 1, true) == (; step = 0, wanted = :collect)
    @test decided(gib ÷ 2, true) == (; step = 0, wanted = :release)
end

@testset "a swap burst counts for a while, and a trickle does not" begin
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
        @test G.bounded_step(free, defaults) == 5gib ÷ 2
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
    free_at_step = G.above_guard(guard + 3gib, total, defaults)
    @test G.bounded_step(free_at_step, defaults) == gib
    @test G.bounded_step(free_at_step - 1, defaults) == 0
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
        @test Set(keys(reading)) == Set((:at, :free, :reusable, :live, :swapping, :compiling, :step, :wanted, :returned, :freed))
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
        decision = G.decide(-gib, 0, false, G.fresh_memory(), 0, defaults)
        @test decision.wanted === :release && decision.memory.fruitless == 0
        @test decision.memory.released === nothing
        for fruitless in 0:5
            later = (; released = 0, largest = 0, fruitless)
            gap = G.release_gap(fruitless)
            @test G.decide(-gib, 0, false, later, (gap - 1) * second, defaults).wanted !== :release
            @test G.decide(-gib, 0, false, later, (gap + 1) * second, defaults).wanted === :release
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
    held = 10gib
    still_low = G.decide(gib - 1, held, false, backed_off, 5second, defaults)
    @test still_low.memory.fruitless == G.MAX_BACKOFF
    recovered = G.decide(gib, held, false, still_low.memory, 6second, defaults)
    @test recovered.memory.fruitless == 0
    @test G.decide(0, held, false, recovered.memory, 9second, defaults).wanted !== :release
    @test G.decide(0, held, false, recovered.memory, 11second, defaults).wanted === :release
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

@testset "allocator walks observe the cooldown or run early after anonymous memory grows" begin
    now, walks = Ref(UInt64(0)), Ref(0)
    resident, swapped, file_backed, in_use, used_by_allocator = Ref(20gib), Ref(0), Ref(0), Ref(4gib), Ref(7gib)
    """Advance the clock and return the simulated allocator counts."""
    walk()::NamedTuple = (walks[] += 1; now[] += 100_000_000; (; used = used_by_allocator[], free = 100gib))
    """Return independent counts for anonymous, total resident and swapped memory."""
    read_resident()::NamedTuple = (; total = resident[] + file_backed[], anonymous = resident[], swapped = swapped[])
    reader = G.ReusableReader(; walk, resident = read_resident, in_use = () -> in_use[], clock = () -> now[])
    @test reader(3gib) == 13gib && walks[] == 1  # 3 GiB are neither reusable nor in use by Julia
    file_backed[] += gib ÷ 2
    @test reader(3gib) == 13gib && walks[] == 1
    file_backed[] += 2gib
    @test reader(3gib) == 13gib && walks[] == 1
    in_use[] += 2gib  # allocations fill the free lists
    @test reader(3gib) == 11gib
    resident[] += gib ÷ 2  # memory new to the process holds the next ones
    in_use[] += gib ÷ 2
    @test reader(3gib) == 11gib
    in_use[] = 4gib  # a collection frees them all
    @test reader(3gib) == 13gib + gib ÷ 2
    resident[] = 6gib  # a trim gave the free lists back
    @test reader(3gib) == 0
    @test walks[] == 1
    now[] = 100_000_000 + 9_999_999_999
    reader(3gib)
    @test walks[] == 1
    now[] += 1
    resident[] = 12gib
    @test reader(3gib) == 5gib && walks[] == 2
    resident[] += 8gib  # a C library takes memory: only a walk tells it from free lists
    used_by_allocator[] += 8gib
    @test reader(3gib) == 5gib && walks[] == 3
    @test reader(3gib) == 5gib && walks[] == 3
    resident[] -= 6gib  # the kernel swaps pages out
    swapped[] += 6gib
    reader(3gib)
    @test walks[] == 3
    resident[] += 6gib  # the job reads them back
    swapped[] -= 6gib
    @test reader(3gib) == 5gib && walks[] == 3
    swapped[] += gib  # the process grows, and the kernel swaps the growth out at once
    reader(3gib)
    @test walks[] == 4
end

@testset "pages that return from swap start no walk, also when the last walk found them there" begin
    resident, swapped, walks = Ref(4gib), Ref(8gib), Ref(0)
    """Simulate a walk that reads 2 GiB of free chunks back from swap."""
    walk()::NamedTuple = (walks[] += 1; resident[] += 2gib; swapped[] -= 2gib; (; used = 3gib, free = 9gib))
    """Return the counters of a process with no file-backed pages."""
    read_resident()::NamedTuple = (; total = resident[], anonymous = resident[], swapped = swapped[])
    reader = G.ReusableReader(; walk, resident = read_resident, in_use = Returns(3gib), clock = Returns(UInt64(5)))
    reader(3gib)
    reader.walk_at = typemax(UInt64)
    for _ in 1:3
        resident[] += 2gib
        swapped[] -= 2gib
        reader(3gib)
    end
    @test swapped[] == 0 && walks[] == 1
end

@testset "between walks, reuse stays within the free lists of the last walk" begin
    resident, in_use, walks = Ref(10gib), Ref(4gib), Ref(0)
    """Return simulated allocator counts with 1 GiB on free lists."""
    walk()::NamedTuple = (walks[] += 1; (; used = 5gib, free = gib))
    """Return the counters for a process with no file-backed or swapped pages."""
    read_resident()::NamedTuple = (; total = resident[], anonymous = resident[], swapped = 0)
    reader = G.ReusableReader(; walk, resident = read_resident, in_use = () -> in_use[], clock = Returns(UInt64(5)))
    @test reader(gib) == gib
    reader.walk_at = typemax(UInt64)
    resident[] += 3gib ÷ 4  # a private mapping
    @test reader(gib) == gib
    in_use[] -= gib ÷ 2  # a collection unmaps a buffer, and a private mapping takes its place
    @test reader(gib) == gib
    in_use[] += gib
    @test reader(gib) == gib ÷ 2
    @test walks[] == 1
end

@testset "a walk limits reuse to pages resident after the scan" begin
    resident = Ref(20gib)
    """Simulate the kernel dropping anonymous pages during the allocator walk."""
    function walk()::NamedTuple
        resident[] = 7gib
        return (; used = 4gib, free = 100gib)
    end
    """Return the counters for a process with no file-backed or swapped pages."""
    read_resident()::NamedTuple = (; total = resident[], anonymous = resident[], swapped = 0)
    reader = G.ReusableReader(; walk, resident = read_resident, in_use = Returns(4gib))
    @test reader(4gib) == 3gib
    @test reader(4gib) == 3gib
end

@testset "reusable memory is the anonymous memory that nothing uses, at most what stays resident past the live heap" begin
    """Return allocator counts with `used` bytes in use."""
    counts(used::Integer, free::Integer = 100gib)::NamedTuple = (; used, free)
    @test G.reusable_bytes(10gib, counts(4gib), 12gib, gib) == 6gib
    @test G.reusable_bytes(10gib, counts(4gib), 12gib, 9gib) == 3gib
    @test G.reusable_bytes(10gib, counts(4gib, 2gib), 12gib, gib) == 2gib  # 4 GiB belong to no allocator
    @test G.reusable_bytes(4gib, counts(5gib), 12gib, gib) == 0
    @test G.reusable_bytes(4gib, counts(gib), gib, 2gib) == 0
    status = Dict("VmRSS" => 900, "RssAnon" => 512, "RssFile" => 388, "VmSwap" => 64)
    """The text of a status file with the lines `names`."""
    status_text(names::Union{AbstractSet{<:AbstractString}, AbstractVector{<:AbstractString}})::String =
        join("$name:\t $(status[name]) kB\n" for name in names)
    @test G.process_resident(status_text(keys(status))) == (; total = 900 * 1024, anonymous = 512 * 1024, swapped = 64 * 1024)
    for missing_line in ("VmRSS", "RssAnon", "VmSwap")
        @test_throws "/proc/self/status has no $missing_line" G.process_resident(status_text(filter(!=(missing_line), collect(keys(status)))))
    end
    Sys.islinux() && @test G.process_resident().total > 0
end

@testset "an unavailable allocator walk gives no reusable credit" begin
    reader = G.host_reader(C_NULL)
    @test reader(gib) == 0
    @test reader(gib ÷ 2) == 0
end

"""Read the reusable bytes of this process by a walk."""
walked()::Int = G.host_reader(G.MALLINFO2())(Int(ccall(:jl_gc_live_bytes, Int64, ())))

if G.MALLINFO2() != C_NULL
    @testset "a walk finds memory that the collector freed, and not memory that a trim gave back" begin
        GC.gc()
        ccall(:malloc_trim, Cint, (Csize_t,), 0)
        code_bytes = Base.jit_total_bytes()
        @test G.allocator_counts().used >= code_bytes
        before = walked()
        # Blocks under glibc's mmap threshold stay on its heaps. The kept ones hold the heap's top, so a free alone gives nothing back.
        blocks = [fill(0x01, 100_000) for _ in 1:10_000]
        @test abs(walked() - before) < gib ÷ 5
        kept = blocks[1:10:end]
        blocks = nothing
        GC.gc()
        @test walked() - before > gib ÷ 2
        ccall(:malloc_trim, Cint, (Csize_t,), 0)
        @test abs(walked() - before) < gib ÷ 5  # glibc's own free count still holds these bytes
        @test length(kept) == 1000
        # One small object in four stays, so the other cells of their pages are empty.
        # The count starts once all objects live: they may first fill cells that earlier tests left empty.
        small = Union{Nothing, Base.RefValue{Int}}[Ref(index) for index in 1:2^22]
        GC.gc()
        filled = walked()
        foreach(index -> index % 4 == 1 || (small[index] = nothing), eachindex(small))
        GC.gc()
        @test walked() - filled ≈ 3 * 2^20 * 2sizeof(Int) rtol = 0.2
        @test count(!isnothing, small) == 2^20
    end
end

@testset "a turn steps by memory the process will reuse, and releases by the kernel's headroom" begin
    mktempdir() do mount
        group = mkpath(joinpath(mount, "job"))
        write(joinpath(group, "memory.max"), string(10gib, "\n"))
        write(joinpath(group, "memory.current"), string(10gib - gib ÷ 2, "\n"))
        write(joinpath(group, "memory.stat"), "inactive_file 0\n")
        limits = G.Limits(; guard_share = 0)
        readings = NamedTuple[]
        read_host = Returns((; available = 10gib, swapped = 0))
        G.turn!(mount, "/job", Returns(nothing), Returns(0), G.fresh_memory(), limits;
                report = Base.Fix1(push!, readings), reusable = Returns(6gib), trim = Returns(0), read_host)
        reading = only(readings)
        @test reading.reusable == 6gib && reading.free == gib ÷ 2 + 6gib
        @test reading.step == (gib ÷ 2 + 6gib - limits.reserve) ÷ 2
        @test reading.wanted === :release  # half a GiB of headroom is below the pressure line
        empty!(readings)
        G.turn!(mount, "/job", Returns(nothing), Returns(0), G.fresh_memory(), limits;
                report = Base.Fix1(push!, readings), reusable = Returns(0), read_host)
        @test only(readings).step == 0
    end
end

@testset "a turn uses the headroom and swap activity after an allocator walk" begin
    mktempdir() do mount
        memory = (; G.fresh_memory()..., swapped = 0, read_at = 0)
        available, swapped, tick = Ref(10gib), Ref(0), Ref(0)
        """Simulate a walk during which the job uses headroom and the host swaps."""
        function reusable(::Integer)::Integer
            tick[] += 5second
            available[] = gib ÷ 2
            swapped[] = gib
            return 0
        end
        """Report the host's current memory counters."""
        read_host()::NamedTuple = (; available = available[], swapped = swapped[])
        readings = NamedTuple[]
        G.turn!(mount, "/job", Returns(nothing), Returns(0), memory, G.Limits(; guard_share = 0);
                reusable, report = Base.Fix1(push!, readings), read_host, read_live = Returns(gib),
                count_compiling = Returns(0), clock = () -> tick[])
        reading = only(readings)
        @test reading.free == gib ÷ 2 && reading.swapping
        @test reading.step == 0 && reading.wanted === :release
    end
end

@testset "a swapping box gets back the memory that the process holds unused" begin
    @test G.trim_due(gib, true, nothing, 0, defaults)
    @test !G.trim_due(gib, false, nothing, 0, defaults)
    @test !G.trim_due(gib - 1, true, nothing, 0, defaults)
    @test !G.trim_due(gib, true, 0, (G.RELEASE_GAP - 1) * second, defaults)
    @test G.trim_due(gib, true, 0, (G.RELEASE_GAP + 1) * second, defaults)
    @test !G.trim_due(gib, true, nothing, 0, G.Limits(; pressure = 0))
    @test G.trim_due(gib, true, nothing, 0, G.Limits(; pressure = 4gib))
    @test !G.trim_due(gib ÷ 2, true, nothing, 0, G.Limits(; pressure = gib ÷ 4))
    mktempdir() do mount
        group = mkpath(joinpath(mount, "job"))
        write(joinpath(group, "memory.max"), string(10gib, "\n"))
        write(joinpath(group, "memory.stat"), "inactive_file 0\n")
        increment, trim_increment = Ref(4gib), Ref(0)
        trims, returned, readings = Ref(0), Ref(gib), NamedTuple[]
        tick = Ref(0)
        clock()::Int = (tick[] += second ÷ 100)
        read_host = Returns((; available = 10gib, swapped = 0))
        """Record the increment that the collector can read."""
        set_increment(step::Integer)::Nothing = (increment[] = step; nothing)
        """Check the increment while a trim is in progress."""
        function trim()::Integer
            @test increment[] == trim_increment[]
            trims[] += 1
            return returned[]
        end
        """Run one turn of a swapping box whose cgroup has `room` bytes left."""
        function run_turn(memory::NamedTuple, room::Integer;
                          count_compiling::CountCompiling = Returns(0))::NamedTuple where {CountCompiling}
            write(joinpath(group, "memory.current"), string(10gib - room, "\n"))
            return G.turn!(mount, "/job", set_increment, Returns(gib), (; memory..., swapped_at = tick[]), G.Limits(; guard_share = 0);
                           reusable = Returns(8gib), trim, report = Base.Fix1(push!, readings), read_host, clock,
                           count_compiling)
        end
        # No earlier step stands, so nothing calls for a collection.
        first_turn = run_turn(G.fresh_memory(), 2gib)
        @test trims[] == 1 && last(readings).returned.bytes == gib && last(readings).wanted === :none
        run_turn(first_turn, 2gib)
        @test trims[] == 1 && last(readings).returned === nothing
        run_turn((; G.fresh_memory()..., largest = 4gib), 2gib)
        @test trims[] == 2 && last(readings).wanted === :collect
        # A release starts the trim cooldown.
        released = run_turn(G.fresh_memory(), 0)
        @test trims[] == 3 && last(readings).wanted === :release
        run_turn(released, 2gib)
        @test trims[] == 3 && last(readings).returned === nothing
        # Trims that free little back off, and one that frees memory ends the backoff.
        returned[], memory = 0, G.fresh_memory()
        for fruitless in 1:3
            memory = run_turn(memory, 2gib)
            @test trims[] == 3 + fruitless && memory.fruitless_trims == fruitless
            tick[] += (G.release_gap(fruitless) - 1) * second
            memory = run_turn(memory, 2gib)
            @test trims[] == 3 + fruitless
            tick[] += second
        end
        returned[] = gib
        @test run_turn(memory, 2gib).fruitless_trims == 0
        # Headroom permits a step during the trim, even though the box still swaps.
        trim_increment[] = 2gib
        run_turn(G.fresh_memory(), 6gib)
        @test last(readings).step == 2gib && last(readings).returned.bytes == gib
        trim_increment[] = 0
        run_turn((; G.fresh_memory()..., compile_seen = true), 6gib; count_compiling = Returns(1))
        @test last(readings).compiling && last(readings).step == 0 && last(readings).returned.bytes == gib
        trim_increment[] = 4gib
        run_turn((; G.fresh_memory()..., compile_seen = true), 10gib; count_compiling = Base.Fix1(popfirst!, [0, 1]))
        @test last(readings).compiling && last(readings).step == 0 && last(readings).wanted === :collect
        trim_increment[] = 2gib
        run_turn(G.fresh_memory(), 6gib; count_compiling = Returns(1))
        @test !last(readings).compiling && last(readings).step == 2gib
    end
end

@testset "under pressure a trim comes first, and a full collection only when it gave too little" begin
    mktempdir() do mount
        group = mkpath(joinpath(mount, "job"))
        write(joinpath(group, "memory.max"), string(10gib, "\n"))
        write(joinpath(group, "memory.stat"), "inactive_file 0\n")
        """Leave the cgroup `room` bytes."""
        leave_room(room::Integer)::Integer = write(joinpath(group, "memory.current"), string(10gib - room, "\n"))
        actions, readings, tick = Symbol[], NamedTuple[], Ref(0)
        clock()::Integer = (tick[] += second ÷ 100)
        """Run one turn with half a GiB of room and `held` reusable bytes, where a trim gives back `trimmable` bytes."""
        function run_turn(memory::NamedTuple, held::Integer, trimmable::Integer; swap_out::Integer = 0, collectable::Integer = gib)::NamedTuple
            empty!(actions)
            leave_room(gib ÷ 2)
            heap, swapped = Ref(2gib), Ref(0)
            """Return memory while the job collects and the host can swap."""
            function trim()::Integer
                push!(actions, :trim)
                leave_room(gib ÷ 2 + trimmable)
                heap[] = gib
                swapped[] = swap_out
                return trimmable
            end
            """Record a full collection and return its freed bytes."""
            release()::Integer = (push!(actions, :release); collectable)
            """Report the host swap counter."""
            read_host()::NamedTuple = (; available = 10gib, swapped = swapped[])
            """Report the live heap."""
            read_live()::Integer = heap[]
            """Reduce reusable credit by the returned bytes after the trim."""
            reusable(live::Integer)::Integer = held - (live == gib ? trimmable : 0)
            return G.turn!(mount, "/job", Returns(nothing), release, memory, G.Limits(; guard_share = 0); reusable, trim,
                           report = Base.Fix1(push!, readings), read_host, read_live, clock)
        end
        # The trim lifts headroom past the pressure limit: no thread stops.
        trimmed = run_turn(G.fresh_memory(), 8gib, 2gib)
        @test actions == [:trim] && trimmed.released === nothing
        @test last(readings).wanted === :none && last(readings).free == gib ÷ 2 + 8gib
        @test last(readings).live == gib && last(readings).reusable == 6gib
        @test last(readings).returned.bytes == 2gib && last(readings).returned.seconds > 0 && last(readings).freed === nothing
        """What a governor knows a quarter second after a turn on a box that did not swap."""
        quiet()::NamedTuple = (; G.fresh_memory()..., swapped = 0, read_at = tick[] - second ÷ 4, swapped_at = nothing)
        # A swap burst during the trim takes the reusable memory out of the step, and too little headroom is left without it.
        swapping = run_turn(quiet(), 8gib, 2gib; swap_out = gib)
        @test last(readings).swapping && last(readings).step == 0 && swapping.swapped == gib
        # A collection during the trim may have set the target 3.25 GiB above the live heap.
        @test last(readings).wanted === :collect && swapping.largest == 0
        # The trim leaves 6.5 GiB of headroom, so the step stays up while the box still counts as swapping.
        run_turn(quiet(), 8gib, 6gib; swap_out = gib)
        @test last(readings).swapping && last(readings).step == 9gib ÷ 4 && last(readings).wanted === :none
        # The trim lasts 10 ms here, so 1 MiB over the trim alone would count as a burst.
        still = run_turn(quiet(), 8gib, 2gib; swap_out = 2^20)
        @test !last(readings).swapping && last(readings).step > 0 && last(readings).wanted === :none && still.swapped == 2^20
        # The first reading spans 0.27 s and the second 0.31 s. A burst that only the first one shows still counts.
        run_turn((; quiet()..., swapped = -round(Int, 0.29 * G.SWAP_RATE)), 8gib, 2gib)
        @test last(readings).swapping && last(readings).step == 0
        # The job fills the returned memory in a few seconds, again and again: trims alone keep up.
        memory = trimmed
        for _ in 1:3
            tick[] += (G.TRIM_GAP + 1) * second
            memory = run_turn(memory, 8gib, 2gib)
            @test actions == [:trim] && memory.released === nothing
        end
        # Pressure is back inside the trim's gap, so the trim did not hold.
        released = run_turn(memory, 8gib, 2gib)
        @test actions == [:release] && released.released !== nothing
        @test last(readings).returned === nothing && last(readings).freed.bytes == gib && last(readings).freed.seconds > 0
        run_turn(released, 8gib, 2gib)
        @test isempty(actions)
        # The trim gives too little or nothing, or the process holds too little to trim.
        for trimmable in (gib ÷ 4, 0)
            memory = run_turn(G.fresh_memory(), 8gib, trimmable)
            @test actions == [:trim, :release]
            @test memory.fruitless == 0 && memory.fruitless_trims == 0
        end
        # Releases that free memory keep their short gap, and a trim still comes before each.
        memory = G.fresh_memory()
        for _ in 1:3
            memory = run_turn(memory, 8gib, 0)
            @test actions == [:trim, :release]
            tick[] += (G.RELEASE_GAP + 1) * second
        end
        # Under pressure alone, nothing helps, and the releases back off with the trims before them.
        memory = G.fresh_memory()
        for fruitless in 1:G.MAX_BACKOFF
            memory = run_turn(memory, 8gib, 0; collectable = 0)
            @test actions == [:trim, :release] && memory.fruitless == fruitless
            tick[] += (G.release_gap(fruitless) - 1) * second
            memory = run_turn(memory, 8gib, 0; collectable = 0)
            @test isempty(actions)
            fruitless < G.MAX_BACKOFF && (tick[] += 2second)
        end
        # Swapping starts before the next release is due, and the process has memory to give back again.
        memory = (; memory..., released = tick[] - 20second, trimmed = tick[] - 20second, swapped_at = tick[])
        memory = run_turn(memory, 8gib, 2gib)
        @test actions == [:trim] && last(readings).swapping && last(readings).returned.bytes == 2gib
        @test memory.fruitless_trims == 0
        run_turn(G.fresh_memory(), gib ÷ 2, 0)
        @test actions == [:release]
    end
end

@testset "the collector step is governed while a job runs, and only then" begin
    step() = Base.JLOptions().heap_target_increment
    G.LIMITS[] = G.Limits(; reserve = 0, smallest = 0, largest = 3, guard_share = 0)
    try
        # A short swap burst on a full box holds the step at 0 for `SWAP_HOLD`, so the job waits past it.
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
    broken(::Timer, ::G.Limits, ::NamedTuple) = error("the governor failed")
    @test G.governed(() -> 0, broken) == 1
    @test G.governed(() -> 7, broken) == 7
    @test_throws ArgumentError G.governed(() -> throw(ArgumentError("the job failed")), broken)
end

@testset "an opted-out job starts no governor" begin
    """Fail if the job starts the governor."""
    unexpected_governor(::Timer, ::G.Limits, ::NamedTuple)::Union{} = error("the governor started")
    previous = G.LIMITS[]
    G.LIMITS[] = G.Limits(; largest = 0, pressure = 0)
    try
        @test G.governed(() -> 0, unexpected_governor) == 0
        @test G.governed(() -> 7, unexpected_governor) == 7
    finally
        G.LIMITS[] = previous
    end
end

@testset "timing an action keeps the precision of its clock" begin
    tick = Ref(big(0))
    measured = G.timed_bytes(Returns(gib), () -> (tick[] += second))
    @test measured.bytes == gib
    @test measured.seconds isa BigFloat && measured.seconds == 1
end

"""Read the collector's counts in a log line."""
read_collector_text(text::AbstractString)::NamedTuple =
    (; (Symbol(found["name"]) => parse(Int, found["count"]) for found in eachmatch(r" (?<name>\w+)=(?<count>\d+)(?= |$)", text))...)

@testset "the decision log writes a line per change, collection, release and heartbeat" begin
    """Make a governor reading for the log."""
    function reading(; at::Integer = 0, step::Integer = 2gib, wanted::Symbol = :none,
                     swapping::Bool = false, compiling::Bool = false, returned::Union{Nothing, NamedTuple} = nothing,
                     freed::Union{Nothing, NamedTuple} = nothing)::NamedTuple
        return (; at, free = 5gib, reusable = 4gib, live = 18gib, swapping, compiling, step, wanted, returned, freed)
    end
    stream = IOBuffer()
    log = G.DecisionLog(stream, "governor.log")
    G.record!(log, reading(); time = 0)
    G.record!(log, reading(; at = 5second, step = 3gib); time = 5)  # same class, inside the heartbeat
    initial_line = only(readlines(seekstart(copy(stream))))
    @test startswith(initial_line, "$(W.clock_text(0)) first step=2.0GiB free=5.0GiB reusable=4.0GiB live=18.0GiB swap=no compile_override=no act=none")
    G.record!(log, reading(; at = 6second, step = 0, swapping = true); time = 6)
    G.record!(log, reading(; at = 7second, step = 0, swapping = true); time = 7)
    G.record!(log, reading(; at = 8second, step = 0, compiling = true, wanted = :collect); time = 8)
    G.record!(log, reading(; at = 8second, step = 0, swapping = true, returned = (; bytes = 2gib, seconds = 0.125)); time = 8)
    G.record!(log, reading(; at = 9second, step = 1gib); time = 9)
    G.record!(log, reading(; at = 10second, step = 1gib, wanted = :release, freed = (; bytes = 3gib, seconds = 2.5)); time = 10)
    G.record!(log, reading(; at = 11second, step = 1gib); time = 11)
    G.record!(log, reading(; at = 11second + round(Int, G.HEARTBEAT * second), step = 1gib); time = 41)
    entries = readlines(seekstart(stream))
    kinds = [split(line, ' ')[2] for line in entries]
    @test kinds == ["first", "zero", "collect", "trim", "step", "release", "beat"]
    @test occursin("swap=yes", entries[2])
    @test occursin("compile_override=yes act=collect", entries[3])
    @test [endswith(line, " trim=2.0GiB trim_time=0.12s") for line in entries] == (kinds .== "trim")
    fields = (:collections, :paused_ns, :allocated_bytes, :stop_ns, :longest_stop_ns, :mark_ns, :sweep_ns, :page_walk_ns)
    @test all(line -> issubset(fields, keys(read_collector_text(line))), entries)
    @test [endswith(line, " release=3.0GiB release_time=2.5s") for line in entries] == (kinds .== "release")
end

@testset "two readings of the collector's counters show the collections and the bytes between them" begin
    before = G.collector_counts()
    bytes = 64 * 1024
    Base.donotdelete(zeros(UInt8, bytes))
    GC.gc(true)
    after = G.collector_counts()
    earlier, later = read_collector_text(G.collector_text(before)), read_collector_text(G.collector_text(after))
    @test earlier == before && later == after
    @test later.collections > earlier.collections
    @test later.allocated_bytes - earlier.allocated_bytes >= bytes
    stopped = later.stop_ns - earlier.stop_ns
    paused = later.paused_ns - earlier.paused_ns
    marked = later.mark_ns - earlier.mark_ns
    swept = later.sweep_ns - earlier.sweep_ns
    walked = later.page_walk_ns - earlier.page_walk_ns
    @test earlier.longest_stop_ns <= later.longest_stop_ns <= max(earlier.longest_stop_ns, stopped)
    @test marked > 0 && walked > 0
    @test marked + swept <= paused
    @test walked <= swept
    enabled = GC.enable(false)
    try
        counts = Base.gc_num()
        reading = G.collector_counts()
        @test reading.paused_ns == counts.total_time
        @test reading.stop_ns == counts.total_time_to_safepoint
        @test reading.longest_stop_ns == counts.max_time_to_safepoint
        @test reading.mark_ns == counts.total_mark_time
        @test reading.sweep_ns == counts.total_sweep_time
        @test reading.page_walk_ns == counts.total_sweep_page_walk_time
    finally
        GC.enable(enabled)
    end
end

@testset "the log trims to its last megabyte at a job's start" begin
    mktempdir() do directory
        path = joinpath(directory, "governor.log")
        write(path, "short\n")
        G.trim_log(path)
        @test read(path, String) == "short\n"
        line = "12:00:00 beat step=1.0GiB free=5.0GiB live=1.0GiB swap=no act=none\n"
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
        G.LIMITS[] = G.Limits(; reserve = 0, smallest = 0, largest = 3)
        bytes = 64 * 1024
        try
            @test G.governed(() -> (sleep(4G.INTERVAL); 0)) == 0
            @test G.governed(() -> (Base.donotdelete(zeros(UInt8, bytes)); 0)) == 0
        finally
            G.LIMITS[] = defaults
            G.LOG_PATH[] = previous_path
        end
        lines = readlines(joinpath(directory, "governor.log"))
        starts = filter(contains(" job start "), lines)
        ends = filter(contains(" job end collections="), lines)
        @test length(starts) == 2 && length(ends) == 2
        @test all(contains("largest=0.0GiB"), starts)
        @test all(contains(" collection_limit=$(G.gib_text(G.collection_limit()))"), starts)
        @test any(contains(" first step="), lines)
        before = read_collector_text(last(starts))
        after = read_collector_text(last(ends))
        @test after.allocated_bytes - before.allocated_bytes >= bytes
    end
end

@testset "the restart reading uses bytes kept by the collection" begin
    allocated = 256 * 1024
    enabled = GC.enable(false)
    try
        before = G.last_live_heap_bytes()
        Base.donotdelete(zeros(UInt8, allocated))
        @test Base.gc_live_bytes() >= before + allocated
        @test G.last_live_heap_bytes() == before
    finally
        GC.enable(enabled)
    end
end

@testset "a daemon restarts only when a full collection leaves over a fifth of its memory budget live" begin
    collections = Ref(0)
    """Check a 25 GiB memory budget with the supplied live heap readings in GiB."""
    function verdict(before::Real, after::Real; first_kept::Real = 1)::Union{Nothing, String}
        collections[] = 0
        G.FIRST_KEPT[] = first_kept * G.GIB
        live = () -> round(Int, G.GIB * (iszero(collections[]) ? before : after))
        return G.kept_memory_problem(25G.GIB; live, collect_all = () -> collections[] += 1)
    end
    @test verdict(4.9, 0) === nothing && iszero(collections[])
    @test verdict(5, 0) === nothing && iszero(collections[])
    @test verdict(9.0, 2.7) === nothing && isone(collections[])
    @test verdict(9, 5) === nothing && isone(collections[])
    @test verdict(9.0, 6.5) == "earlier runs left 6.5GiB of live memory, over the 5.0GiB allowed under a memory budget of 25.0GiB"
    @test isone(collections[])
    # A restart cannot help when one run alone leaves this much.
    @test verdict(9, 6.5; first_kept = 6) === nothing && iszero(collections[])
    @test verdict(13, 12.5; first_kept = 6) isa String
    @test verdict(14, 13; first_kept = 11) isa String  # half of the budget is the most
    G.FIRST_KEPT[] = nothing
    @test G.kept_memory_problem(25G.GIB; live = () -> 6G.GIB, collect_all = error) === nothing
    @test G.FIRST_KEPT[] == 6G.GIB
    G.FIRST_KEPT[] = nothing
end
