# WarmDaemon

`warmd` runs Julia scripts and test suites in a warm daemon, one daemon per repository and box.
The first run after a start compiles what it calls. Later runs reuse that compiled code.

## Parts

```text
bin/warmd              client, daemon launcher and restart loop (Python 3.11+, stdlib only)
src/WarmDaemon.jl      the server: loads the tree, runs DaemonMode's server on a Unix socket
src/wrapper.jl         the file DaemonMode runs for each request; it calls `run_request`
src/gate.jl            Revise gate: apply edits, or restart cold, or drop stale cached test modules
src/runner.jl          warm `@testitem` runner and the script-suite runner
src/stale.jl           scan for fields, methods and bindings that name a replaced type
systemd/warmd@.service user unit, one instance per repository
install.sh             install on a box and restart one repository's daemon
```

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
        Wrapper-->>Client: WARMD-REVISE and reason; the daemon exits for a cold restart
    end
```

## Install

Run `install.sh BOX REPO` from a checkout of this repository at `main` (`jj new main`).
REPO is a jj workspace whose root holds a `warmd.toml`.
The script refuses when the checkout's files differ from `main`'s, and it prints the `main` commit it installs.
The script refuses while a client holds the daemon's lock.
Install on a box before a boxrun job that runs warmd starts there: boxrun binds `~/.local/state/warmd` writable only when it exists at job start.

- Code goes to `~/.local/share/warmd`. The client link goes to `~/.local/bin/warmd`.
- State goes to `~/.local/state/warmd/NAME`: tree, socket, status, fault, start problem, lock and item duration files.
- `warmd test` starts the items longest first, by their last run's seconds in `durations.toml`, which outlives daemon restarts.
- A systemd box gets the unit `warmd@NAME`. The local machine's unit runs in `background.slice` under `MemoryHigh=18G`.
- A box without user systemd gets `warmd loop NAME` under `setsid nohup`.

## warmd.toml

| Key | Meaning |
|---|---|
| `name` | Daemon name; letters, digits, `_`, `.`, `-` |
| `package` | Package directory, from the repository root |
| `project` | Environment the daemon runs, from `package` |
| `julia` | Optional juliaup channel, such as `fork` |
| `hashed` | Files whose change restarts the daemon (Project and Manifest files) |
| `preload` | Optional environments, from `package`, whose packages load at start; a load that fails fails the start |
| `gpu_packages` | Optional packages that load only in GPU items |
| `startup` | Optional Julia code that runs in `Main` after the packages load |
| `test.mode` | `testitems` (needs `dir`) or `script` (needs `entry`) |
| `test.dir` | Directory of `@testitem` files, from `package` |
| `test.entry` | Script that runs the suite, from `package` |
| `test.gpu_env` | Optional variable that `warmd test --gpu` sets to 1; `warmd test` refuses any other value |
| `test.cpu_use_floor` | Optional least CPU use of a warm whole-suite run |
| `test.test_suffixes`, `test.setup_suffixes` | Optional file suffixes of test and setup files |

## Commands

Run the commands from the root of a boxrun job directory. `bin/warmd` lists the commands and exit codes.

```sh
warmd run SCRIPT [ARGS...]
warmd test [--gpu] [FILES...]
warmd stop
warmd status
```

## Restarts

- A start fails when the tree's package, a preload package or an extension fails to load. The waiting client exits 79 and names it.
- A run that leaves an extension failed to load fails and names it. The next run restarts the daemon cold.
- The gate queues each tracked file whose inode, mtime or size changed since the last gate stamped it. It stamps before Revise reads and does not wait for Revise's file watcher.
- A change to a hashed file or to the installed warmd restarts the daemon before the run.
- Edits that Revise cannot apply restart the daemon cold. The client retries once.
- A daemon can exit before it takes a run, as for a restart. The client then sends the run once more to the next daemon.
- A tree package that names a replaced type restarts the daemon cold.
- Stale types only in cached test modules drop those modules. The run builds them again, with no restart.
- A cached item or setup builds again when the content of a file it included changes. Revise tracks none of those files.

## Tests

```sh
uv run --no-project --with pytest --with hypothesis python -m pytest -q test/test_warmd.py
julia --project=test -t2 test/runtests.jl
```

Set `WARMD_JULIA_TESTS=1` to run the client tests that start Julia daemons. Run them inside a boxrun job.
