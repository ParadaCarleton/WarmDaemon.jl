@testset "SerialGate hands a non-serial item to a worker while the serial slots are full" begin
    gate = W.SerialGate.Dispatcher(["s1", "s2", "s3", "p1"], startswith("s"); limit = 1)
    @test W.SerialGate.next!(gate) == "s1"
    @test W.SerialGate.next!(gate) == "p1"  # s2 waits for the slot of s1
    task = Threads.@spawn W.SerialGate.next!(gate)
    sleep(0.1)
    @test !istaskdone(task)  # only serial items remain and the gate is full
    W.SerialGate.finish!(gate, "s1")
    @test fetch(task) == "s2"
    W.SerialGate.finish!(gate, "s2")
    @test W.SerialGate.next!(gate) == "s3"
    W.SerialGate.finish!(gate, "s3")
    @test W.SerialGate.next!(gate) === nothing
end

@testset "dispatch does not rescan blocked serial items" begin
    checks = Ref(0)
    """Count each classification."""
    function serial_item(item::AbstractString)::Bool
        checks[] += 1
        return startswith(item, 's')
    end
    items = [fill("serial", 100); fill("plain", 100)]
    gate = W.SerialGate.Dispatcher(items, serial_item; limit = 1)
    @test W.SerialGate.next!(gate) == "serial"
    for _ in 1:100
        @test W.SerialGate.next!(gate) == "plain"
    end
    @test checks[] == length(items)
end

@testset "SerialGate lets limit serial items run at once and keeps start order" begin
    gate = W.SerialGate.Dispatcher(["s1", "s2", "s3"], startswith("s"); limit = 2)
    @test [W.SerialGate.next!(gate), W.SerialGate.next!(gate)] == ["s1", "s2"]
    task = Threads.@spawn W.SerialGate.next!(gate)
    sleep(0.1)
    @test !istaskdone(task)
    W.SerialGate.finish!(gate, "s2")
    @test fetch(task) == "s3"
end

@testset "SerialGate close! wakes a waiting worker with nothing" begin
    gate = W.SerialGate.Dispatcher(["s1", "s2"], startswith("s"); limit = 1)
    @test W.SerialGate.next!(gate) == "s1"
    task = Threads.@spawn W.SerialGate.next!(gate)
    sleep(0.1)
    W.SerialGate.close!(gate)
    @test fetch(task) === nothing
    @test W.SerialGate.next!(gate) === nothing
end

@testset "an external lane uses the same serial slots as the queue" begin
    gate = W.SerialGate.Dispatcher(["s1", "s2"], startswith("s"); limit = 1)
    @test W.SerialGate.next!(gate) == "s1"
    lane = @async W.SerialGate.enter!(gate, "serial from the GPU lane")
    yield()
    @test !istaskdone(lane)
    W.SerialGate.finish!(gate, "s1")
    @test fetch(lane)
    shared = @async W.SerialGate.next!(gate)
    yield()
    @test !istaskdone(shared)
    W.SerialGate.finish!(gate, "serial from the GPU lane")
    @test fetch(shared) == "s2"
    W.SerialGate.finish!(gate, "s2")
end

@testset "SerialGate rejects a limit below 1 and a finish without a slot" begin
    @test_throws ArgumentError W.SerialGate.Dispatcher(["s1"], startswith("s"); limit = 0)
    gate = W.SerialGate.Dispatcher(["s1"], startswith("s"); limit = 1)
    @test_throws ErrorException W.SerialGate.finish!(gate, "s1")
end

@testset "SerialGate accepts a callable classifier and a narrow integer limit" begin
    gate = W.SerialGate.Dispatcher([true, false], Bool; limit = Int32(1))
    @test W.SerialGate.next!(gate) === true
    W.SerialGate.finish!(gate, true)
    @test W.SerialGate.next!(gate) === false
end

@testset "SerialGate runs every item once under many workers" begin
    items = [string(index % 3 == 0 ? "s" : "p", index) for index in 1:60]
    gate = W.SerialGate.Dispatcher(items, startswith("s"); limit = 2)
    active, peak = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    lock, done = ReentrantLock(), String[]
    workers = map(1:Threads.nthreads()) do _
        Threads.@spawn while true
            item = W.SerialGate.next!(gate)
            isnothing(item) && break
            if startswith(item, "s")
                Threads.atomic_max!(peak, Threads.atomic_add!(active, 1) + 1)
                sleep(0.005)
                Threads.atomic_sub!(active, 1)
            end
            Base.@lock lock push!(done, item)
            W.SerialGate.finish!(gate, item)
        end
    end
    foreach(wait, workers)
    @test sort(done) == sort(items)
    @test peak[] <= 2
end

@testset "SerialGate refuses a second finish of one item" begin
    gate = W.SerialGate.Dispatcher(["s1", "s2", "s3", "s4"], startswith("s"); limit = 2)
    @test [W.SerialGate.next!(gate), W.SerialGate.next!(gate)] == ["s1", "s2"]
    W.SerialGate.finish!(gate, "s1")
    @test_throws ErrorException W.SerialGate.finish!(gate, "s1")  # it would free the slot of s2
    @test W.SerialGate.next!(gate) == "s3"  # one slot was free, and now both are held; s4 waits
    task = Threads.@spawn W.SerialGate.next!(gate)
    sleep(0.1)
    @test !istaskdone(task)
    W.SerialGate.close!(gate)
    @test fetch(task) === nothing
end
