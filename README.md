# WarmDaemon

`warmd` runs Julia scripts and test suites in a warm daemon for each repository and box.
The first run after a start loads the repository's packages and compiles what it calls. Later runs reuse that work.

DaemonMode comes from the `warmd` branch of the fork `ParadaCarleton/DaemonMode.jl`, pinned in `Project.toml`.
Each fix on that branch also has its own branch in the fork.

## Request flow

```mermaid
sequenceDiagram
    participant Client as warmd run/test
    participant Daemon as DaemonMode server
    participant Wrapper as wrapper.jl
    Client->>Client: copy .boxrun-files into the tree (sync lock)
    Client->>Daemon: runfile request (tree, wrapper, protocol, kind, env, script, args)
    Daemon->>Wrapper: include in a fresh module
    Wrapper->>Wrapper: Revise gate
    alt edits applied
        Wrapper-->>Client: WARMD-ACK, output, exit code
    else edits not applied
        Wrapper-->>Client: WARMD-ACK, error, exit code 1
    end
```

## Install

Run `install.sh BOX REPO` from a checkout of this repository at `main` (`jj new main`).
Use `localhost` or an SSH host for `BOX`.
REPO is a jj workspace whose root holds a `warmd.toml`.
The script refuses when the checkout's files differ from `main`'s, and it prints the `main` commit it installs.
The script refuses while a client holds the daemon's lock.
The script sends SIGKILL to a daemon on Linux that still holds its lock 10 seconds after the stop.
`warmd run` and `warmd test` exit 69 after 90 s without a running daemon of the requested name.
On a box without systemd or launchd, run `~/.local/state/warmd/NAME/loop.sh` at boot.
Run the script as the user who installed warmd on that box.
On macOS, the daemon runs every logical CPU.
Set the box's CPU count in boxrun to that number.
The installer loads `dev.warmd.NAME` from `launchd/warmd.plist`.
The agent runs the daemon at nice 20 without a QoS clamp. On an idle 8-core Mac, the Utility clamp cut the work of 16 niced threads to a third.
The plist sets launchd's `ProcessType` to `Interactive` to remove the default CPU and I/O throttling.
With the default type, a busy thread got 0.60 to 0.68 of a CPU (17 runs of 2 s on a mostly idle Mac), and 0.90 to 1.00 with `Interactive` (19 runs).
The plist sets `LowPriorityIO`, so the daemon's disk use yields to the user's.
The Mac needs `python3` 3.11 or later first in `PATH` and juliaup in `~/.juliaup/bin`.
Install or link the Julia channel selected in `warmd.toml` for the account that runs the agent.

Install on a box before a boxrun job that runs warmd starts there: boxrun binds `~/.local/state/warmd` writable only when it exists at job start.

## warmd.toml

| Key | Meaning |
|---|---|
| `name` | Repository daemon name. Use letters, digits, `_`, `.`, or `-`. The side lane reserves the `-side` suffix. |
| `package` | Package directory, from the repository root |
| `project` | Environment the daemon runs, from `package` |
| `julia` | Optional juliaup channel, such as `fork` |
| `hashed` | Project and Manifest files to check for environment changes |
| `image_ignores` | Optional packages that the repository's own image build leaves out. warmd itself does not read them |
| `preload` | Optional environments, from `package`, whose packages load at the first run; a load that fails fails that run |
| `gpu_packages` | Optional package imports that identify GPU items |
| `startup` | Optional Julia code that runs in `Main` after the packages load |
| `test.mode` | `testitems` (needs `dir`) or `script` (needs `entry`) |
| `test.dir` | Directory of `@testitem` files, from `package` |
| `test.entry` | Script that runs the suite, from `package` |
| `test.cpu_use_floor` | Optional CPU use below which a warm whole-suite run prints a warning; a cold run reruns its CPU items to measure it |
| `test.test_suffixes`, `test.setup_suffixes` | Optional file suffixes of test and setup files |
| `test.skip_sources` | Optional source directories relative to `package`. Enable test selection by change. `startup` must then read no file. |

A `@testsetup` can use another one (`using ..Other`, `import Main: Other`). The runner builds the used setup first, and builds both again after a change in it.
The runner reads these imports from the source text. It builds each setup that an import names, also when the import stands in an inactive `@static` or `if` branch.
Put code for one platform inside the setup that needs it.

## Side lane

The default daemon runs on every CPU of its box, so a job that reserves fewer CPUs cannot use it (exit 78).
A second daemon, `NAME-side`, runs on a fixed thread count and serves jobs that reserve exactly that count.
Install it with `install.sh BOX REPO SIDE_THREADS` (Linux boxes only).
It runs beside the default daemon with its own tree, lock and loaded packages, so it uses its own memory.
Start a job with `boxrun start BOX DIR --from WORKSPACE --cpus SIDE_THREADS` and `WARMD_LANE=side` in its command.
`warmd run` and `warmd test` exit 80 when the box has under 4 GiB available before side-lane dispatch.
A box holds one side lane per repository.
Install while no job runs on either lane: an install replaces the shared code directory.

## Commands

Run the commands from a boxrun job directory or a subdirectory of it. `bin/warmd` lists the commands and exit codes.

For a `testitems` suite, run `warmd test --gpu-only` to select items with imports from `gpu_packages`.
The selection checks imports in item bodies and their setups.
The GPU lane runs one shared item at a time.
A regular HyperQueue suite with a CPU-only reservation runs all shared items in the CPU lane.
Items tagged `:alone` still run one at a time after the shared items.
Pass `--gpus 1` to Boxrun for GPU jobs.

## Skipped test items

With `test.skip_sources`, `warmd test` skips the items that no change since their last pass reaches.
[Fallout](https://github.com/ParadaCarleton/Fallout.jl) finds what a change reaches.
The run prints the number of skipped items and the selection rules.
Use `warmd test --all` to run every item.
Use it also after a change that no file shows, such as an environment variable that a test reads.
That run names each failed item that would have been skipped (`WARMD-SKIPS MISSED`).

Each run leaves a record in `STATE/NAME/skips`, so ordinary work keeps the skips current.
A record holds the items that passed and failed, the files of the job, and the functions that each passed item's compiled code reaches.
A later run compares its files with those of up to 8 records, the closest first.
One record that no change reaches the item from is enough to skip it.
An item runs if it failed in the newest record that names it, or if no record holds a pass of it.
A GPU item's pass in a job without a GPU counts only for jobs without a GPU.
Install Git before using the skips.

A record holds for one Julia build, platform and installed runner.
It skips nothing if a package of it is gone, comes from another source or has other preferences,
if a package in the tree no longer declares one of its extensions, and if a file changed in a path package beside the tested one.
An added package keeps the skips: code that starts to use it is itself a change.
A change beside the tests in a file other than a `.jl` file reaches the items whose code names the file or a folder of it.

To share records between boxes, copy the folders in `STATE/NAME/skips/JULIA_COMMIT`. Copy each folder's `record.toml` last: a folder without it counts for nothing.
warmd deletes a record once 8 newer ones hold a pass of each of its items.

## Script globals

Julia frees no module, so a run's globals stay in the daemon unless warmd clears them.
After each run, warmd sets the script's plain globals to `nothing`, also in its submodules.
Make each task, timer and callback of a script end before the script does. Later, it reads `nothing` and fails.
Keep big data in plain globals. A constant keeps its value. A typed global keeps it unless its type admits `nothing`.
The run's output names each kept global that reaches 64 MiB.

## Script methods

A script can replace a method of a package, or add a method to a package's function (`Package.f(x) = 1`, `@eval Package f(x) = 1`, `Base.include(Package, file)`).
After each run, warmd deletes those methods, and Julia calls the package's own methods again.
The methods of a test item stay, because the daemon keeps the item's module for the next run.
A method that a script adds to an overlay table (`Base.Experimental.@overlay`) stays too.

In two cases, warmd cannot tell whose a new method is:

- A script and other code, for example a package, both include its file.
- It comes from text that something evaluated outside the script's module (`Base.include_string(Package, text)`).

The daemon then deletes nothing and restarts cold before the next request. The journal names the file or the method.
To evaluate text without a restart, make a module inside the script's module (`module Scratch end`). A `Module(:Scratch)` is outside it.
Warmd does not see one replacement: text that a run evaluates under the name of a file that a package includes during the same run.

## Usage report

Each `warmd run` ends with `WARMD-USE` lines on stderr, so no script has to measure its own use of the box.
The daemon's log takes the lines of a job whose client left, as after `boxrun stop`, on a best effort: a daemon that ends first writes none.

The lines give:

- wall, collector and compile seconds, the wait for threads to stop, and allocated bytes
- mean box-wide NVIDIA device utilization for jobs with a GPU reservation
- the mean number of threads that worked, contended for a lock, sat in CUDA calls, stopped for the collector, or were idle
- the functions with the most sampled lock contention
- the source files of the project with the most work
- the functions of the project with the most threads inside
- the functions whose own code held the most threads; an anonymous function counts as the named function outside it
- serial steps: functions that ran for at least 20% of the run with at most half of the default threads busy
- the number of idle GPU samples and the longest idle streak on one device

The project is the daemon's tree, the packages that the active project takes by path, and the script.
No project needs configuration.

A function includes its closures and `@threads` loops.
Functions that always appear together share one entry: `outer > inner (file)`.
A serial step does not count the moments that a reported caller or callee already counts.
Two steps without a call between them both count the moments that they share.
The report reads only the stacks of running threads.
A step that only waits, with no running thread, gets no line.

Julia threads without a task spin, so the box's CPU use counts them as busy. The report counts them as idle.
The report counts active contention in Base's `ReentrantLock` slow path separately from work.
A thread in the scheduler, including one whose task parked for a lock, counts as idle.
Serial steps exclude lock contention from the busy-thread count.
On Linux, the report samples threads every 0.1 s by default.
On Linux builds with libunwind, the daemon enlarges the stack unwinding cache (`src/unwind_cache.jl`).
Stacks with more than 128 distinct addresses can take milliseconds to sample with the default cache.
On macOS, set `WARMD_SAMPLE=yes` to sample threads once per second.
On macOS, samples cost more as the daemon compiles more code.
At that rate, the sampler used about one third of a core in one macdev run.
The usage sampler skips scripts that name `Profile`, directly or in a detected include.
Set `WARMD_SAMPLE=no` if a script needs the profiler and this check misses it.
Julia 1.14 refuses `Profile.init` while the usage sampler runs.

## Suite profile

Each `warmd test` of `@testitem`s samples its items by time and by allocated bytes, and prints the same `WARMD-USE` thread lines.
The report assigns each sampled allocation to the innermost project function on its stack, including callers of library code.
It ranks those functions by estimated bytes and gives each estimate's standard error.

- The profile covers the items that run together. It stops before the `:alone` items, because those may measure time or allocations.
- The samplers read each thread's stack once a second and keep about one allocation for each 256 MiB.
- `ITEMS-time.folded` weights each stack in millionths of a mean profiler sweep.
- `ITEMS-allocations.folded` weights each stack by its estimated bytes.
- `ITEMS` is `AllItems`, `CpuItems` or `GpuItems`. The warm rerun of a cold suite writes `CpuItems`.
- The files go to `out/profile` in a boxrun job. Elsewhere they go to `~/.local/state/warmd/NAME/profile`.
- Open a file in a flamegraph viewer that reads folded stacks, such as <https://speedscope.app>.
- The runner isolates items and setups that name `Profile` or `@profile`.
- Tag an item `:alone` if it calls a profiler through an indirect reference.
- `WARMD_SAMPLE=no` turns the profile off. It is off by default on macOS, where samples cost more.
- Allocation sampling requires a Julia build whose `Profile.Allocs.start` takes `bytes_per_sample`. Other builds run the time sampler only.

The allocation sampler keeps an allocation of `size` bytes with probability `min(1, size / 256 MiB)`.
Each smaller allocation that it keeps stands for 256 MiB, so one sample never decides a large function's bytes.

## Collector

The daemon adjusts Julia's heap target increment based on available memory on Linux and macOS.
It does this while a `warmd run` or `warmd test` job runs.
This lets the heap grow further between collections when memory is available.
Two consecutive readings with compiling tasks limit the step to a third of the live heap.
By default Julia sizes the step itself when that third is under 512 MiB.
A large step can spread the compiler's objects over pages that the process keeps.
With a larger live heap, Julia's own step can fall under 300 MiB, and the other threads of the job then stop for a collection many times a second.
The governor collects when it enters this mode with an increment still possible that exceeds 1 GiB and twice the step.
The mode ends two seconds after the last reading with compiling tasks.
This rule applies on Julia builds with `Base.compiling_task_count`.
During a detected swap burst, the governor counts only the free memory that the kernel reports.
With default limits, 10 GiB of kernel headroom still permits the maximum increment.
During such a burst, or when a release is due, the governor first tries a trim.
A trim returns unused memory to the OS.
Julia threads can continue during a trim.
A trim needs an estimate of at least 1 GiB of reusable memory.
A trim for swapping waits at least 10 seconds after the last trim or pressure release in the job.
A trim before a release waits 2 seconds after the previous trim or release.
If that wait blocks the trim, a due release proceeds directly.
A pressure limit of zero disables trims.
By default, it subtracts 10% of total RAM from available host memory before applying any cgroup limit.
On Linux with glibc allocator counters, the governor adds an estimate of reusable memory to this headroom.
The estimate subtracts allocations tracked by glibc, Julia's small-object pools, and compiled code from anonymous resident memory.
The estimate is limited to resident memory beyond the live heap.
Outside compilation, the default limits set a 1 GiB increment at 3 to 4 GiB free by this count.
Below 3 GiB, the governor sets the increment to zero.
Julia resumes adaptive sizing at the next automatic collection.
It releases memory when less than 1 GiB is still free after the trim, before that credit.
A release runs a full collection, which stops every Julia thread. At least 10 seconds pass between releases.
A release that reduces resident memory by less than 256 MiB doubles the gap, up to 160 seconds.
A drop of at least 256 MiB restores the 10-second gap.
Trims for swapping double their own gap by the same rule. A trim before a release runs only when the gap of the releases has passed too.
The gap also returns to 10 seconds when headroom reaches the pressure threshold.
To set different limits, add this line to `startup`.

```julia
WarmDaemon.Governor.LIMITS[] = WarmDaemon.Governor.Limits(; largest = 8 * 2^30)
```

`src/governor.jl` lists the limits.
During a governed job, read `governor.log` in the daemon's state directory, for example `~/.local/state/warmd/NAME/governor.log`.
The governor logs changes between zero and positive increments, collections, releases, and trims.
It also logs a reading after 30 seconds without a log entry.
Each reading includes the increment, free memory, reusable memory, live heap, swap state, and action.
`compile_override=yes` means the governor limits the increment to a third of the live heap, or leaves it to Julia, because of current or recent compilation.
It also gives the bytes and seconds of a trim and of a release.
The collector's counters run from the start of the daemon.
They count collections, nanoseconds by phase, and bytes allocated by Julia.
Add `stop_ns` to `paused_ns` to include the safepoint wait in the collection time.
`longest_stop_ns` is the longest safepoint wait since the daemon started.
If it increases between log lines, use the later value as the longest wait in that interval.
If it stays equal, the interval's longest wait is unknown.
`mark_ns` and `sweep_ns` are parts of `paused_ns`.
`page_walk_ns` is part of `sweep_ns`.
Subtract the cumulative counts on two lines of one job to measure collections, total phase times, and allocations.
For the whole job, subtract the start line from the end line.
The end line includes the collection that restores adaptive sizing.
At the start of a job, the governor trims a log over 4 MiB to its last 1 MiB.

At daemon start, warmd sets Julia's internal heap limit to the budget used to calculate the heap hint.
The stock collector schedules a full sweep when its measured heap exceeds 80% of that limit.
Other full-sweep triggers still apply.

To disable the governor, add this line to `startup`.

```julia
WarmDaemon.Governor.LIMITS[] = WarmDaemon.Governor.Limits(; largest = 0, pressure = 0)
```

## Restarts

- A start installs the tree's packages, loads warmd and serves. It loads no package of the tree: hq owns every box's CPUs, so the daemon works only while a client waits.
- The daemon keeps Julia's cache of machine code in `~/.local/state/warmd/objcache`, in one folder for each minor version of Julia. A cold start then loads code that an earlier daemon compiled. Each cache drops old code past 2 GiB, and its file takes at most 4 GiB of disk.
- warmd's dependencies resolve in the tree's Manifest first, so a tree may pin one, such as Revise, to a fork.
- The first run precompiles and loads the tree. Its client gets the output.
- The load fails when the tree's package, a preload package, an extension or the startup code fails. That run exits 79 and names the problem, then the daemon exits.
- A start that fails before it serves fails the waiting client with exit 79.
- A client that leaves during a load ends the daemon and its child processes.
- When a client leaves during a run, the daemon polls the job's main task for a wait at which to send an `InterruptException`.
- Only the job's main task receives an interrupt.
- The next client syncs its files after the stopped job ends, so that job reads no newer file.
- When the job ends, the daemon ends its child processes and releases memory.
- The daemon accepts the next request after a one-second sample below 0.25 cores of CPU use.
- The daemon gives the job, its cleanup and the sample 300 s in total after the client disconnects.
- The daemon exits at the limit, even if work such as compilation continues.
- The supervisor starts stopping the daemon's process tree if the request stays active for 360 s after it detects the client's exit.
- The supervisor first stops that tree. A process that does not stop within 10 s, or that no listing of the tree finds in that time, can escape the kill.
- A task that the job started can sleep through that sample and wake during the next request.
- A lost race between the wait check and the interrupt can end the daemon, as every stop did before.
- Revise redefines structs, constants and types in the running daemon. A source edit that applies never restarts it.
- A run fails when Revise cannot apply an edit, or when it leaves an extension failed to load.
- After the first edit, the daemon loads waiting extensions that depend on the tree's packages from source. A compile worker would build them against the code from before the edits.
- The daemon calls `WarmDaemon.CODE_CHANGE_HOOKS` after it applies an edit or deletes methods a script lent to other modules.
- The Mooncake hook clears its shared interpreter caches. Rebuild prepared caches kept in package globals after an edit.
- The Enzyme hook ends each derivative that outlived the code it was compiled from. The next call compiles it again. The journal names the function of each one.
- Such a derivative rests on code that has ended, or itself has a call that has met another method since the last search. A new or replaced Enzyme rule ends all derivatives, since Enzyme makes each one depend on every rule.
- A revision that fails after it began applying edits leaves definitions half-applied. The next request restarts the daemon cold.
- Before applying edits, warmd parses changed tracked sources and follows top-level includes with literal paths.
- The check also lowers each statement whose macros only rewrite code, such as `@inbounds`. It leaves package macros, `@enum`, `@static` and new modules to Revise.
- A syntax error found by this check fails the run before Revise changes definitions.
- The gate queues each tracked file whose inode, mtime or size changed since the last gate stamped it. It stamps before Revise reads and does not wait for Revise's file watcher.
- A change to a hashed Project or Manifest file installs in the running daemon.
- A manifest that moves a loaded dependency to another release or path restarts the daemon before the run.
- Dropping a loaded package can keep the daemon.
- Restart if an extension can use the dropped package or Revise still tracks a missing file of that package.
- Restart if a dropped package returns from another source.
- Restart if the preferences of a loaded package change.
- Edits to your own source files reload in the running daemon.
- The daemon restarts after a change to a setting in `warmd.toml`. A changed comment or `test` option keeps it, except `test.mode`.
- Each run reads the `test` options again.
- A new installed warmd or system image applies when the daemon next starts.
- A daemon on Julia's default image restarts when the installed image matches the tree.
- It does not restart again for an image that its Julia refused.
- A CUDA context with a sticky error, or with work still pending after 30 s, restarts the daemon cold before the next run (`WarmDaemonCUDAExt`).
- A daemon that keeps too much memory live between runs restarts cold before the next run. The limit is twice what its first run left, but at least a fifth and at most half of its memory budget.
- A daemon can exit before it takes a run, as for a restart. The client then sends the run once more to the next daemon.
- A cached item or setup builds again when the content of a file it included changes. Revise tracks none of those files.

## System images

- A start runs on the system image in `~/.local/state/warmd/NAME/image`: `sysimage.so` and `stamp.toml`.
- The side lane `NAME-side` uses the image folder of `NAME`.
- Put the Julia build in the stamp as `julia = "1.13.4+d10f2f4"`.
- Put the tree-relative manifest path in the stamp as `manifest = "Package/Manifest.toml"`.
- In `[sources]`, give the tree hash of each package in the image.
- Use `""` as the source of a standard library.
- Set `os = "Darwin"` for a macOS image or `os = "Linux"` for a Linux image.
- The daemon rejects an image with a different operating system in its stamp.
- The start requires the Julia build named by the stamp.
- The start compares image sources with the tree's manifests for that Julia version.
- The tree can contain additional packages.
- Child processes launched through `Base.julia_cmd()` use the same image.
- An image package that the tree does not list changes nothing for the start. The tree still cannot load it by name.
- The start refuses the image if a Project or local preferences file sets preferences of an image package.
- Otherwise the start runs on Julia's default image and writes one line to stderr with the reason.
- To install an image while jobs run, make `image` a link to a new folder that holds both files.
- Move the link with one rename (Python's `os.replace`). A start follows the link once.
- Hold the exclusive `images.lock` during publication and pruning. A start holds it shared while it pins the image folder.
- A daemon holds a shared `flock` on its image's folder. Delete an old folder only while you hold its exclusive lock.
- A daemon already using a custom image keeps it until its next start.

## Profile signals

- Send `SIGUSR1` (Linux) or `SIGINFO` (macOS) to the daemon's Julia process.
- Julia writes each thread's backtrace at once to its current stderr. During a request, that is the running job's output.
- Julia samples for one second by default when its profiler is free.
- On Linux, wait at least two seconds after the previous profile ends before sending `SIGUSR1`.
- Set a different sampling duration with `Profile.set_peek_duration`.
- The usage sampler holds the profiler while sampling is enabled.
- Pass `WARMD_SAMPLE=no` to leave the profiler available for a signal. Sampling is already off by default on macOS.
- The daemon writes the sampled stacks, by thread and task, to its log.
  - For systemd, run `journalctl --user -u warmd@NAME`.
  - For a shell loop, read `~/.local/state/warmd/NAME/loop.log`.
  - For macOS, read `~/.local/state/warmd/NAME/daemon.log`.
- The signal also turns on Julia's compile trace. The daemon writes each trace line to its journal, never to a client.
- When the usage sampler holds the profiler, Julia leaves the trace on. The first request after a trace line turns it off and journals it.
- A signal to an idle daemon starts a short profile, and Julia turns the trace off when it ends. A request waits for that profile first.
- A full journal drops trace lines. The daemon keeps reading them, so no run waits on the trace.
- A run's own `@trace_compile` also writes to the journal. End it before the run ends.

## One run without a daemon

Set `test.mode = "testitems"` in `warmd.toml`.
Start a Julia process with the tree's test environment as its project.
Make `WarmDaemon` available on Julia's load path.
Call `WarmDaemon.run_tree(tree)` to run the CPU items once.
Shared items run in parallel, and `:alone` items run in series.
The call returns whether the run passed.

Generate a system image trace with this command.

```sh
julia --project=/path/to/tree/package/test -t auto --trace-compile=trace.jl \
  -e 'import WarmDaemon; exit(WarmDaemon.run_tree(ARGS[1]) ? 0 : 1)' -- /path/to/tree
```

## Item order

Within each lane, workers prefer items without a recorded duration, then the longest eligible items.
The daemon keeps timing history in `durations.toml` beside its status file.
`install.sh` seeds the file from the installing machine when the destination box has no copy.

At the start of a run, one task compiles the GPU kernels that the run's GPU items launched before.
The daemon keeps the list of each item's kernels in `kernels.toml` beside its status file.
A kernel leaves the list when its item passes ten times in a row without it.
A kernel that is not listed yet compiles at its first launch, in the middle of the item. The run's report names the slowest of them, with their seconds.
`warmd run` does the same for a script, by its path. It loads the `gpu_packages` first if the script has listed kernels.
A script that fails or is stopped keeps its list and adds the kernels that it launched.
The runner compiles the bodies of the GPU lane's later items and of the `:alone` items beside the shared items.
A lane item that compiles for minutes then holds up no other lane item.

After shared items finish, run `:alone` items one at a time.
Each item runs in its own task, so an item that calls `@async` pins no later item to its thread.
Read a literal environment key outside macro arguments to keep the item eligible for parallel execution.
Use `ENV["KEY"]`, `haskey(ENV, "KEY")`, or `get(ENV, "KEY", default)` for these reads.
An item runs alone if the runner detects a replacement of a lookup name in its body or setups.
An item with a visible `cd` call runs alone.
The runner restores the working directory after preparing each item and after running each serial item.
Pass directories as arguments to keep items eligible for parallel execution.
Tag an item `:alone` if a helper outside its body and setups changes the environment or the folder.

## Tests

```sh
uv run --no-project --with pytest --with pytest-xdist --with hypothesis python -m pytest -q -n auto test/test_warmd.py
julia --project=test -t2 test/runtests.jl
```

Set `WARMD_JULIA_TESTS=1` to run the client tests that start Julia daemons. Run them inside a boxrun job.
Each pytest worker starts its own daemons in its own state directories. Run the Julia tests beside pytest; they use 2 threads.
