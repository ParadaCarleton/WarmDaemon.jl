"""Tests of the warmd client and daemon start. From the repository root:
uv run --no-project --with pytest --with hypothesis pytest -c /dev/null test/test_warmd.py
Tests that start Julia run only with WARMD_JULIA_TESTS=1."""
import fcntl
import importlib.machinery
import importlib.util
import os
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "bin" / "warmd"
sys.dont_write_bytecode = True  # a cache file in bin/ would reach the installed copy
loader = importlib.machinery.SourceFileLoader("warmd", str(CLIENT))
warmd = importlib.util.module_from_spec(importlib.util.spec_from_loader("warmd", loader))
loader.exec_module(warmd)

CONFIG = """name = "toy"
package = "Toy"
project = "test"
hashed = ["Toy/Project.toml", "Toy/test/Project.toml"]

[test]
mode = "testitems"
dir = "test"
gpu_env = "TOY_GPU"
"""
HASHED = ("Toy/Project.toml", "Toy/test/Project.toml")
SCRIPT = "hello.jl"
# Variables that set the daemon's thread count; a test inside a boxrun job inherits OMP_NUM_THREADS.
THREAD_VARIABLES = ("WARMD_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT")


@pytest.fixture
def state() -> Iterator[Path]:
    """A short WARMD_STATE: a unix socket path allows about 100 characters."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as name:
        yield Path(name)


def make_repo(root: Path, config: str = CONFIG) -> Path:
    """A boxrun job directory: warmd.toml, the hashed files, a script and the `.boxrun-files` list of them."""
    for name in HASHED:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    (root / "warmd.toml").write_text(config)
    (root / SCRIPT).write_text("")
    (root / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *HASHED, SCRIPT)))
    return root


def client(state: Path, cwd: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(CLIENT), *args], cwd=cwd, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "2", **env})


def start(state: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run `warmd daemon toy` for at most 8 s."""
    return subprocess.run([str(CLIENT), "daemon", "toy"], capture_output=True, text=True, timeout=8,
                          env={**{k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES}, "WARMD_STATE": str(state), "WARMD_SUPERVISED": "1", **env})


def repo_hash(repo: Path) -> str:
    return warmd.tree_hash(repo, warmd.read_config(repo))


def write_status(state: Path, tree_hash: str, threads: int, supervised: bool = True, pid: int | None = None) -> None:
    home = state / "toy"
    home.mkdir(parents=True, exist_ok=True)
    (home / "status").write_text(f'hash = "{tree_hash}"\ncode_hash = "{warmd.code_hash()}"\npid = {pid or os.getpid()}\n'
                                 f'threads = {threads}\nsupervised = {str(supervised).lower()}\nwrapper = "/warmd/wrapper.jl"\n')


def serve(state: Path, threads: int, tree_hash: str, requests: list[list[str]], replies: tuple[bytes, ...] = (),
          supervised: bool = True) -> socket.socket:
    """A fake daemon: it writes a status file and speaks DaemonMode. An end request is recorded as ["STOP"]; a runfile
    request as its lines, answered with the next of `replies`, then with an ACK, `hi` and exit code 0."""
    pending = list(replies)
    write_status(state, tree_hash, threads, supervised)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(state / "toy" / "sock"))
    server.listen()

    def loop() -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn, conn.makefile("rb") as reader:  # the reader shares the socket; closing both sends EOF
                mode = reader.readline().decode().strip()
                if mode == "DaemonMode::client_end":
                    requests.append(["STOP"])
                    conn.sendall(b"DaemonMode::sync_end\n")
                elif mode == "DaemonMode::runfile":
                    requests.append([reader.readline().decode().rstrip("\n") for _ in range(3)])
                    conn.sendall(pending.pop(0) if pending else b"\x1eWARMD-ACK\nhi\nDaemonMode::end_ok\n")

    threading.Thread(target=loop, daemon=True).start()
    return server


def arguments(request: list[str]) -> list[str]:
    """The wrapper arguments of a recorded runfile request, parsed as DaemonMode parses them."""
    return re.findall(r'"((?:[^"\\]|\\.)*)"|\'\'', request[2])


@pytest.mark.parametrize("command", [["run", SCRIPT], ["test"], ["stop"], ["status"]])
def test_the_client_refuses_a_cwd_without_warmd_toml(state: Path, tmp_path: Path, command: list[str]) -> None:
    done = client(state, tmp_path, *command)
    assert done.returncode == 64 and "warmd.toml" in done.stderr


def test_the_client_rejects_unknown_commands(state: Path, tmp_path: Path) -> None:
    assert client(state, make_repo(tmp_path), "frobnicate").returncode == 64


@pytest.mark.parametrize(("edit", "message"), [
    (lambda text: text.replace('name = "toy"\n', ""), "lacks name"),
    (lambda text: text + 'extra = 1\n', "unknown keys extra"),
    (lambda text: text.replace('"test"\nhashed', '1\nhashed'), "project must be a str"),
    (lambda text: text.replace('hashed = ["Toy/Project.toml"', 'hashed = [1'), "hashed must be a list of strings"),
    (lambda text: text.replace('name = "toy"', 'name = "../up"'), "must match"),
    (lambda text: text.replace('mode = "testitems"', 'mode = "pytest"'), "test.mode must be one of"),
    (lambda text: text.replace('dir = "test"\n', ""), "test lacks dir"),
    (lambda text: text.replace('dir = "test"', 'dir = "test"\nentry = "runtests.jl"'), "unknown keys entry"),
    (lambda text: text + 'cpu_use_floor = "high"\n', "cpu_use_floor must be a float"),
])
def test_the_client_refuses_a_wrong_warmd_toml(state: Path, tmp_path: Path, edit, message: str) -> None:
    done = client(state, make_repo(tmp_path, edit(CONFIG)), "test")
    assert done.returncode == 64 and message in done.stderr, done.stderr


def test_a_floor_may_be_an_integer(tmp_path: Path) -> None:
    assert warmd.read_config(make_repo(tmp_path, CONFIG + "cpu_use_floor = 1\n")).gpu_env == "TOY_GPU"


def test_the_client_refuses_a_cwd_without_a_hashed_file(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / HASHED[1]).unlink()
    done = client(state, repo, "test")
    assert done.returncode == 64 and HASHED[1] in done.stderr
    assert not (state / "toy" / "tree").exists()


def test_the_daemon_fails_on_a_tree_without_a_hashed_file(state: Path) -> None:
    tree = make_repo(state / "toy" / "tree")
    (tree / HASHED[0]).unlink()
    done = start(state, WARMD_THREADS="2")
    assert done.returncode == 2 and f"{HASHED[0]} missing" in done.stderr and "missing" in (state / "toy" / "fault").read_text()


def test_the_daemon_fails_on_a_tree_with_a_wrong_warmd_toml(state: Path) -> None:
    make_repo(state / "toy" / "tree", CONFIG + "extra = 1\n")
    done = start(state, WARMD_THREADS="2")
    assert done.returncode == 2 and "unknown keys extra" in (state / "toy" / "fault").read_text()


def fake_julia(tmp_path: Path, body: str) -> str:
    """A PATH whose `julia` runs the bash `body`; `$ARGV` holds its arguments on one line."""
    fake = tmp_path / "bin" / "julia"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(f"#!/usr/bin/env bash\nARGV=\"${{*//$'\\n'/ }}\"\n{body}\n")
    fake.chmod(0o755)
    return f"{fake.parent}:{os.environ['PATH']}"


@pytest.mark.parametrize(("override", "want"), [({"WARMD_THREADS": "3"}, "3"), ({"OMP_NUM_THREADS": "2"}, "2"),
                                                ({"WARMD_THREADS": "3", "OMP_NUM_THREADS": "2"}, "3"), ({}, str(len(os.sched_getaffinity(0)))),
                                                ({"OMP_THREAD_LIMIT": "2"}, str(len(os.sched_getaffinity(0))))])
def test_the_daemon_runs_and_precompiles_on_every_core_unless_told(state: Path, tmp_path: Path, override: dict[str, str], want: str) -> None:
    """The daemon takes every core of its box; the start's precompile uses the same count."""
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, f'echo "$JULIA_NUM_PRECOMPILE_TASKS $ARGV" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    done = start(state, PATH=path, **override)
    assert done.returncode == 0, done.stderr
    precompile, server = [line.split() for line in (tmp_path / "calls").read_text().splitlines()]
    assert precompile[0] == server[0] == server[server.index("-t") + 1] == want
    assert any(re.fullmatch(r"--heap-size-hint=[1-9][0-9]*M", argument) for argument in server)
    assert not (state / "toy" / "status").exists(), "the start left the status of a daemon that exited"


def test_the_daemon_keeps_item_durations_in_its_state_directory(state: Path, tmp_path: Path) -> None:
    """The daemon saves each item's seconds there, so a restarted daemon still starts the longest items first."""
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, f'echo "$WARMD_DURATIONS" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    assert start(state, WARMD_THREADS="2", PATH=path).returncode == 0
    assert (tmp_path / "calls").read_text().splitlines() == [str(state / "toy" / "durations.toml")] * 2


def test_the_daemon_runs_the_configured_julia_channel(state: Path, tmp_path: Path) -> None:
    make_repo(state / "toy" / "tree", 'julia = "fork"\n' + CONFIG)
    path = fake_julia(tmp_path, f'echo "$1" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    assert start(state, WARMD_THREADS="2", PATH=path).returncode == 0
    assert (tmp_path / "calls").read_text().split() == ["+fork", "+fork"]


def test_the_daemon_stacks_the_preload_environments_and_warmd(state: Path, tmp_path: Path) -> None:
    make_repo(state / "toy" / "tree", 'preload = ["benchmark"]\n' + CONFIG)
    path = fake_julia(tmp_path, f'echo "$JULIA_LOAD_PATH" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    assert start(state, WARMD_THREADS="2", PATH=path).returncode == 0
    tree = state / "toy" / "tree"
    assert (tmp_path / "calls").read_text().splitlines()[1] == f"@:{tree / 'Toy' / 'benchmark'}:{ROOT}:@stdlib"


def test_the_daemon_holds_the_sync_lock_while_it_precompiles_the_tree(state: Path, tmp_path: Path) -> None:
    """The precompile reads the tree; a client syncing then would mix two revisions."""
    make_repo(state / "toy" / "tree")
    probe = f"flock -n {state / 'toy' / 'sync.lock'} true && echo free || echo held"
    path = fake_julia(tmp_path, f'[[ $* == *Pkg.precompile* ]] && {{ {probe}; }} >> {tmp_path / "lock"}\n'
                                f'[[ $* == *serve* ]] && {{ {probe}; }} >> {tmp_path / "lock"}\nexit 0')
    start(state, WARMD_THREADS="2", PATH=path)
    assert (tmp_path / "lock").read_text().split() == ["held", "free"]


@pytest.mark.parametrize("threads", ["auto", "0", "-1"])
def test_the_daemon_needs_a_fixed_thread_count(state: Path, threads: str) -> None:
    done = start(state, WARMD_THREADS=threads)
    assert done.returncode == 2 and "thread count" in done.stderr


@pytest.mark.parametrize("flag", ["", "yes"])
def test_the_daemon_needs_to_know_whether_a_supervisor_restarts_it(state: Path, flag: str) -> None:
    """A client restarts only a supervised daemon, so the start must say which it is."""
    done = start(state, WARMD_THREADS="2", WARMD_SUPERVISED=flag)
    assert done.returncode == 2 and "WARMD_SUPERVISED" in done.stderr and "WARMD_SUPERVISED" in (state / "toy" / "fault").read_text()


def test_the_daemon_waits_with_a_message_for_an_empty_tree(state: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired) as waiting:
        start(state)
    assert b"waiting for the first warmd run" in waiting.value.stdout


@pytest.mark.parametrize(("failing", "code", "reason"), [
    ("Pkg.precompile", 9, "precompile failed"),
    ("serve", 9, "code 9 before it served"),
    ("serve", 0, "code 0 before it served"),
])
def test_the_daemon_leaves_a_fault_only_for_a_start_that_never_served(state: Path, tmp_path: Path, failing: str, code: int, reason: str) -> None:
    """A planned restart (exit 3 after the status exists) clears the last fault and leaves none."""
    make_repo(state / "toy" / "tree")
    done = start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, f"[[ $* == *{failing}* ]] && exit {code}\nexit 0"))
    assert done.returncode == 2 and reason in (state / "toy" / "fault").read_text(), done.stderr
    (tmp_path / "bin" / "julia").write_text('#!/usr/bin/env bash\n[[ $* == *serve* ]] && { touch "$WARMD_STATUS"; exit 3; }\nexit 0\n')
    done = start(state, WARMD_THREADS="2", PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert done.returncode == 3 and not (state / "toy" / "fault").exists(), done.stderr


def test_a_start_fault_quotes_what_the_server_failed_to_load(state: Path, tmp_path: Path) -> None:
    """A later start that fails for another reason quotes no earlier problem."""
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, '[[ $* == *serve* ]] && { printf "extension E of P failed to load" > "$WARMD_START_PROBLEM"; exit 1; }\nexit 0')
    done = start(state, WARMD_THREADS="2", PATH=path)
    assert done.returncode == 2 and "warmd daemon: extension E of P failed to load" in (state / "toy" / "fault").read_text(), done.stderr
    (tmp_path / "bin" / "julia").write_text('#!/usr/bin/env bash\n[[ $* == *serve* ]] && exit 9\nexit 0\n')
    done = start(state, WARMD_THREADS="2", PATH=path)
    fault = (state / "toy" / "fault").read_text()
    assert done.returncode == 2 and "code 9" in fault and "extension E" not in fault, done.stderr


def test_a_failed_daemon_start_fails_the_waiting_client_at_once(state: Path, tmp_path: Path) -> None:
    """Regression: a daemon that failed every start left the client waiting up to two hours with no reason."""
    repo, started = make_repo(tmp_path), time.monotonic()
    waiting = subprocess.Popen([str(CLIENT), "run", SCRIPT], cwd=repo, stderr=subprocess.PIPE, text=True,
                               env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "60"})
    time.sleep(3)
    assert start(state, WARMD_THREADS="0").returncode == 2
    _, stderr = waiting.communicate(timeout=30)
    assert waiting.returncode == 79 and "bad thread count" in stderr, stderr
    assert time.monotonic() - started < 30


def test_a_fault_from_before_the_client_waits_does_not_fail_it(state: Path, tmp_path: Path) -> None:
    """The client's sync may have fixed the tree that failed, so only the next start's fault counts."""
    assert start(state, WARMD_THREADS="0").returncode == 2
    done = client(state, make_repo(tmp_path), "run", SCRIPT, WARMD_WAIT_SECONDS="4")
    assert done.returncode == 73, done.stderr


@pytest.mark.parametrize(("reserved", "message"), [("2", "reserved 2 CPUs"), ("8", "reserved 8 CPUs"), ("invalid", "reserved invalid"), (None, "reserved None")])
def test_the_client_requires_a_reservation_of_the_daemons_threads(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    reserved: str | None, message: str) -> None:
    """Each daemon job must reserve every daemon thread, and nothing runs otherwise."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    done = client(state, repo, "test", **({} if reserved is None else {"OMP_NUM_THREADS": reserved}))
    server.close()
    assert done.returncode == 78 and message in done.stderr and "all 6" in done.stderr and "a boxrun job" in done.stderr and not requests


def test_the_client_runs_the_script_with_its_arguments_and_environment(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    done = client(state, repo, "run", SCRIPT, "a b", "", OMP_NUM_THREADS="6", WARMD_PROBE='x"y')
    server.close()
    assert done.returncode == 0 and done.stdout == "hi\n", done.stderr
    directory, wrapper, _ = requests[0]
    # The run works in the job directory; the daemon reads the script from its tree.
    assert directory == str(repo.resolve()) and wrapper == "/warmd/wrapper.jl"
    fields = arguments(requests[0])
    count = int(fields[2])
    assert fields[:2] == ["warmd-1", "run"] and r'WARMD_PROBE=x\"y' in fields[3:3 + count]
    assert fields[3 + count:] == [SCRIPT, "a b", ""]


@pytest.mark.parametrize(("args", "env", "expected"), [(["test"], {}, None), (["test", "--gpu"], {}, "1"), (["test"], {"TOY_GPU": "1"}, "1")])
def test_the_client_sends_the_gpu_variable_only_for_gpu_runs(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              args: list[str], env: dict[str, str], expected: str | None) -> None:
    monkeypatch.delenv("TOY_GPU", raising=False)
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    done = client(state, repo, *args, "test/a_tests.jl", OMP_NUM_THREADS="6", **env)
    server.close()
    fields = arguments(requests[0])
    assert done.returncode == 0 and fields[1] == "test" and fields[-2:] == ["", "test/a_tests.jl"] and "--gpu" not in fields
    assert next((field for field in fields if field.startswith("TOY_GPU=")), None) == (None if expected is None else f"TOY_GPU={expected}")


def test_gpu_runs_need_a_gpu_variable(state: Path, tmp_path: Path) -> None:
    done = client(state, make_repo(tmp_path, CONFIG.replace('gpu_env = "TOY_GPU"\n', "")), "test", "--gpu")
    assert done.returncode == 64 and "gpu_env" in done.stderr


@pytest.mark.parametrize("setting", ["0", "", "yes"])
def test_the_client_refuses_a_gpu_variable_other_than_1(state: Path, tmp_path: Path, setting: str) -> None:
    """Regression: a GPU item's skip tests only whether the variable is set, so TOY_GPU=0 ran the GPU items."""
    done = client(state, make_repo(tmp_path), "test", "test/a_tests.jl", TOY_GPU=setting)
    assert done.returncode == 64 and f"TOY_GPU={setting}: GPU items run whenever it is set" in done.stderr, done.stderr


def test_the_client_syncs_only_after_the_daemon_releases_the_sync_lock(state: Path, tmp_path: Path) -> None:
    """The daemon holds the sync lock while its start reads the tree; a sync under it would mix two revisions."""
    repo = make_repo(tmp_path)
    server = serve(state, 6, repo_hash(repo), [])
    with open(state / "toy" / "sync.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        waiting = subprocess.Popen([str(CLIENT), "test"], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "10", "OMP_NUM_THREADS": "6"})
        time.sleep(3)
        synced_while_held = (state / "toy" / "tree" / SCRIPT).exists()
    _, stderr = waiting.communicate(timeout=60)
    server.close()
    assert not synced_while_held and waiting.returncode == 0 and (state / "toy" / "tree" / SCRIPT).exists(), stderr


def test_the_client_restarts_a_supervised_daemon_whose_hashed_files_changed(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, "0" * 40, requests)
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    server.close()
    # The fake never restarts, so the client times out waiting for a new daemon; it stops the old one before the sync.
    assert done.returncode == 73 and requests and all(request == ["STOP"] for request in requests) and "hashed file changed" in done.stderr, done.stderr


def test_the_client_restarts_a_daemon_of_another_installed_warmd(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    status = state / "toy" / "status"
    status.write_text(re.sub(r'code_hash = "\w+"', 'code_hash = "old"', status.read_text()))
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    server.close()
    assert done.returncode == 73 and requests[0] == ["STOP"] and "installed warmd changed" in done.stderr, done.stderr


def test_the_client_exits_at_once_rather_than_restart_an_unsupervised_daemon(state: Path, tmp_path: Path) -> None:
    """Regression: a client stopped a private daemon for its changed Manifest, then waited an hour for a restart."""
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, "0" * 40, requests, supervised=False)
    done = client(state, repo, "test", OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="60")
    server.close()
    assert done.returncode == 80 and not requests and "no unit or loop" in done.stderr, done.stderr


def test_the_client_exits_at_once_when_a_failed_revision_ends_an_unsupervised_daemon(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests, replies=(b"\x1eWARMD-REVISE\nsyntax error\n",), supervised=False)
    done = client(state, repo, "test", OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="60")
    server.close()
    assert done.returncode == 80 and len(requests) == 1 and "syntax error" in done.stderr and "Revise could not apply" in done.stderr, done.stderr


def test_the_client_retries_once_after_a_failed_revision_then_gives_up(state: Path, tmp_path: Path) -> None:
    """A supervised daemon exits after REVISE; the client waits for the next one and gives up after its second REVISE."""
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests, replies=(b"\x1eWARMD-REVISE\nfirst\n",) * 2)

    def restarted() -> None:
        """The next daemon: a new status once the first request arrived."""
        while not requests:
            time.sleep(0.05)
        write_status(state, repo_hash(repo), 6, pid=os.getppid())

    threading.Thread(target=restarted).start()
    done = client(state, repo, "test", OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="30")
    server.close()
    assert done.returncode == 77 and len(requests) == 2 and "twice" in done.stderr, done.stderr


def listen_at(path: Path) -> socket.socket:
    """A listening socket at `path` that accepts nothing until asked."""
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    listener.listen()
    return listener


def listen(state: Path) -> socket.socket:
    """The listening socket of a fake daemon at `state`."""
    return listen_at(state / "toy" / "sock")


def drop_one_run(listener: socket.socket, state: Path, reply: bytes, exiting: subprocess.Popen[bytes] | None = None,
                 read_run: bool = False) -> None:
    """A fake daemon's last connection: it sends `reply` and closes. The client reads a reset, or an end of the reply when
    the daemon read the run first. The `exiting` daemon process ends first, as a daemon that exits for a restart does."""
    while True:
        conn, _ = listener.accept()
        with conn:
            if not conn.recv(1, socket.MSG_PEEK):
                continue  # a status check's empty connection
            received = b""
            while read_run and received.count(b"\n") < 4:
                received += conn.recv(65536)
            conn.sendall(reply)
            if exiting:
                exiting.kill()
                exiting.wait()
            break
    listener.close()
    (state / "toy" / "sock").unlink()


def test_a_run_reaches_no_daemon_that_is_gone_or_drops_it_while_the_client_sends(state: Path) -> None:
    """A socket file with no daemon, a socket that refuses, and a daemon that exits during the send each count as gone."""
    home = warmd.Home(state)
    assert warmd.deliver(home, b"run") is None
    with socket.socket(socket.AF_UNIX) as refusing:
        refusing.bind(str(home.sock))
        assert warmd.deliver(home, b"run") is None
    home.sock.unlink()
    listener = listen_at(home.sock)
    threading.Timer(0.5, listener.close).start()  # closes while the send waits on the full socket buffer
    assert warmd.deliver(home, b"x" * 50_000_000) is None


@pytest.mark.parametrize("read_run", [False, True])
def test_the_client_sends_the_run_again_when_the_daemon_exited_before_it_took_the_run(state: Path, tmp_path: Path, read_run: bool) -> None:
    """Regression: a run sent as the daemon exited for a restart got a reset connection, and its job died."""
    repo = make_repo(tmp_path)
    exiting = subprocess.Popen(["sleep", "60"])
    write_status(state, repo_hash(repo), 6, pid=exiting.pid)
    listener, requests, servers = listen(state), [], []

    def restart() -> None:
        drop_one_run(listener, state, b"", exiting, read_run)
        servers.append(serve(state, 6, repo_hash(repo), requests))

    threading.Thread(target=restart).start()
    done = client(state, repo, "run", SCRIPT, OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="30")
    servers[0].close()
    assert (done.returncode, done.stdout, len(requests)) == (0, "hi\n", 1) and "exited before it took the run" in done.stderr, done.stderr


@pytest.mark.parametrize(("reply", "stdout", "message"), [
    (b"", "", "kept running"),
    (b"\x1eWARMD-ACK\npartial", "partial", "before the exit code"),
])
def test_the_client_sends_no_run_again_to_a_live_daemon_or_after_the_run_started(state: Path, tmp_path: Path, reply: bytes, stdout: str,
                                                                                message: str) -> None:
    """A reset from a daemon that keeps running, or after the daemon acknowledged the run, fails the run at once."""
    repo = make_repo(tmp_path)
    write_status(state, repo_hash(repo), 6)
    listener = listen(state)
    threading.Thread(target=drop_one_run, args=(listener, state, reply)).start()
    done = client(state, repo, "run", SCRIPT, OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="30")
    assert (done.returncode, done.stdout) == (70, stdout) and message in done.stderr and "Traceback" not in done.stderr, done.stderr


@pytest.mark.parametrize(("reply", "code", "stdout"), [
    (b"\x1eWARMD-ACK\nout\nDaemonMode::end_er:3\n", 3, "out\n"),
    (b"\x1eWARMD-ACK\nout\nDaemonMode::end_er\n", 1, "out\n"),
    (b"\x1eWARMD-ACK\nno newline DaemonMode::end_ok\n", 0, "no newline "),
    (b"\x1eWARMD-ACK\nDaemonMode::end_ok\nmore\nDaemonMode::end_ok\n", 0, "DaemonMode::end_ok\nmore\n"),
    (b"\x1eWARMD-ACK\npartial", 70, "partial"),
    (b"ERROR: no such file\nDaemonMode::end_er\n", 70, ""),
])
def test_the_client_reads_the_exit_code_from_the_end_of_the_reply(state: Path, tmp_path: Path, reply: bytes, code: int, stdout: str) -> None:
    repo = make_repo(tmp_path)
    server = serve(state, 6, repo_hash(repo), [], replies=(reply,))
    done = client(state, repo, "run", SCRIPT, OMP_NUM_THREADS="6")
    server.close()
    assert (done.returncode, done.stdout) == (code, stdout), done.stderr


def test_the_client_refuses_a_status_of_another_version(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (state / "toy").mkdir(parents=True)
    (state / "toy" / "status").write_text(f'hash = "{repo_hash(repo)}"\npid = {os.getpid()}\n')
    done = client(state, repo, "test", OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="60")
    assert done.returncode == 70 and "another warmd version" in done.stderr, done.stderr


def test_a_status_without_a_live_server_counts_as_no_daemon(state: Path, tmp_path: Path) -> None:
    """A daemon that crashed leaves its status file; the client waits for a new one."""
    repo = make_repo(tmp_path)
    write_status(state, repo_hash(repo), 6)
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    assert done.returncode == 73 and "daemon wait timed out" in done.stderr, done.stderr


def test_the_client_syncs_only_the_files_boxrun_copied(state: Path, tmp_path: Path) -> None:
    """Regression: a test file deleted from main stayed in a reused job directory, and the daemon ran it."""
    repo = make_repo(tmp_path)
    (repo / "stale_tests.jl").write_text("stale")
    (state / "toy" / "tree" / "test").mkdir(parents=True)
    (state / "toy" / "tree" / "test" / "old_tests.jl").write_text("old")
    server = serve(state, 6, repo_hash(repo), [])
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    server.close()
    assert done.returncode == 0, done.stderr
    tree = sorted(path.relative_to(state / "toy" / "tree").as_posix() for path in (state / "toy" / "tree").rglob("*") if path.is_file())
    assert tree == sorted(["warmd.toml", *HASHED, SCRIPT])


def test_the_client_keeps_the_manifests_the_daemon_resolved_and_deletes_other_unlisted_files(state: Path, tmp_path: Path) -> None:
    """Regression: the sync deleted an untracked manifest that the start resolved, so a OtherPackage test file
    could not load JLArrays."""
    repo = make_repo(tmp_path)
    tree = state / "toy" / "tree"
    manifests = ["Toy/test/Manifest.toml", "Toy/JuliaManifest-v1.13.toml", "Manifest-v1.12.toml"]
    for name in [*manifests, "test/old_tests.jl", "Toy/test/Manifest.toml.bak"]:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("resolved")
    server = serve(state, 6, repo_hash(repo), [])
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    server.close()
    assert done.returncode == 0, done.stderr
    assert sorted(path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file()) == sorted(["warmd.toml", *HASHED, SCRIPT, *manifests])


def test_the_client_syncs_a_script_the_job_wrote_and_sends_an_outside_script_by_its_path(state: Path, tmp_path: Path) -> None:
    """Regression: a job wrote X.jl into its folder after the copy, and the daemon found no X.jl in its tree."""
    repo = make_repo(tmp_path / "repo")
    (repo / "written.jl").write_text("println(1)")
    outside = tmp_path / "outside.jl"
    outside.write_text("println(2)")
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    written = client(state, repo, "run", "./written.jl", OMP_NUM_THREADS="6")
    synced = (state / "toy" / "tree" / "written.jl").read_text()
    far = client(state, repo, "run", "../outside.jl", OMP_NUM_THREADS="6")
    server.close()
    assert written.returncode == 0 and far.returncode == 0, written.stderr + far.stderr
    assert synced == "println(1)"
    scripts = [fields[3 + int(fields[2])] for fields in map(arguments, requests)]
    assert scripts == ["written.jl", str(outside.resolve())]
    # Each run syncs the copied files and its own script, so the earlier run's script leaves the tree.
    assert not (state / "toy" / "tree" / "outside.jl").exists() and not (state / "toy" / "tree" / "written.jl").exists()


@pytest.mark.parametrize(("files", "want"), [("", "x.jl\n"), ("a\n", "a\nx.jl\n"), ("a", "a\nx.jl\n"), ("a\nx.jl\n", "a\nx.jl\n")])
def test_a_script_joins_the_file_list_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: str, want: str) -> None:
    monkeypatch.chdir(tmp_path)
    assert warmd.script_request("x.jl", files) == ("x.jl", want)


@pytest.mark.parametrize("command", [["run", SCRIPT], ["test"], ["stop"]])
def test_the_client_names_a_read_only_state_directory(state: Path, tmp_path: Path, command: list[str]) -> None:
    """Regression: a job sandbox mounted the state directory read-only, and the client died in a traceback."""
    (state / "toy").mkdir()
    (state / "toy").chmod(0o555)
    try:
        done = client(state, make_repo(tmp_path), *command)
    finally:
        (state / "toy").chmod(0o755)
    assert done.returncode == 74 and "is read-only here" in done.stderr and "Traceback" not in done.stderr, done.stderr


def test_the_client_refuses_a_job_directory_without_the_copied_file_list(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / ".boxrun-files").unlink()
    done = client(state, repo, "test")
    assert done.returncode == 64 and ".boxrun-files" in done.stderr


def test_the_client_refuses_a_missing_script(state: Path, tmp_path: Path) -> None:
    assert client(state, make_repo(tmp_path), "run", "missing.jl").returncode == 66


def test_the_client_waits_for_the_lock_then_times_out(state: Path, tmp_path: Path) -> None:
    """Regression: a second client used to fail at once while the first ran."""
    (state / "toy").mkdir(parents=True)
    with open(state / "toy" / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = client(state, make_repo(tmp_path), "test")
    assert done.returncode == 73 and "lock wait timed out" in done.stderr


def test_stop_waits_for_the_daemon_reply(state: Path, tmp_path: Path) -> None:
    """Regression: the client closed at once, the daemon's reply failed with EPIPE, and the daemon never exited."""
    repo = make_repo(tmp_path)
    write_status(state, repo_hash(repo), 6)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(state / "toy" / "sock"))
    server.listen()
    outcome: list[str] = []

    def reply() -> None:
        while True:
            conn, _ = server.accept()
            if conn.makefile("rb").readline():  # the status probe sends nothing
                break
        time.sleep(0.5)
        try:
            conn.sendall(b"DaemonMode::sync_end\n")
            outcome.append("sent")
        except OSError:
            outcome.append("broken")

    thread = threading.Thread(target=reply)
    thread.start()
    done = client(state, repo, "stop")
    thread.join()
    server.close()
    assert done.returncode == 0 and outcome == ["sent"], done.stderr


def test_stop_leaves_a_daemon_running_while_a_client_holds_the_lock(state: Path, tmp_path: Path) -> None:
    """Regression: a stop killed the daemon while another client's script ran."""
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    with open(state / "toy" / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = client(state, repo, "stop")
        busy = client(state, repo, "status")
    server.close()
    assert done.returncode == 76 and "stop refused" in done.stderr and not requests
    assert busy.returncode == 0 and "busy" in busy.stdout


def test_status_names_the_last_start_fault(state: Path, tmp_path: Path) -> None:
    assert start(state, WARMD_THREADS="0").returncode == 2
    done = client(state, make_repo(tmp_path), "status")
    assert done.returncode == 70 and "bad thread count" in done.stderr


@given(st.lists(st.text(), max_size=8))
def test_quoted_arguments_split_back_into_the_arguments(args: list[str]) -> None:
    """A Python port of DaemonMode's `parse_arguments` reads the line back; the Julia test checks the original."""
    line = warmd.quote_arguments(args)
    assert "\n" not in line and "\r" not in line
    assert parse_arguments(line) == args


def parse_arguments(line: str) -> list[str]:
    """DaemonMode's parser for the lines `quote_arguments` writes: double-quoted with escapes, or `''`."""
    if line == '""':
        return []
    escapes = {"\\": "\\", '"': '"', "n": "\n", "r": "\r"}
    return [escaped and re.sub(r'\\([\\"nr])', lambda found: escapes[found[1]], escaped[1:-1]) or ""
            for escaped in re.findall(r'"(?:[^"\\]|\\.)*"|\'\'', line)]


@settings(max_examples=300)
@given(st.binary(max_size=200), st.sampled_from([b"ok", b"er", b"er:3", b"er:-2", b"er:255"]), st.lists(st.integers(1, 64), max_size=6))
def test_the_stream_keeps_every_output_byte_and_reads_the_code(output: bytes, ending: bytes, cuts: list[int]) -> None:
    """Output in any chunking, holding anything, keeps its bytes; only the final token ends the reply."""
    reply = output + b"DaemonMode::end_" + ending + b"\n"
    held, written = b"", b""
    pieces, at = [], 0
    for cut in cuts:
        pieces.append(reply[at:at + cut])
        at += cut
    pieces.append(reply[at:])
    for piece in pieces:
        held += piece
        cut = warmd.token_start(held)
        written += held[:cut]
        held = held[cut:]
    token = warmd.FINAL_TOKEN.fullmatch(held)
    assert token is not None and written == output
    assert (0 if token[1] == b"ok" else int(token[2] or 1)) == {b"ok": 0, b"er": 1, b"er:3": 3, b"er:-2": -2, b"er:255": 255}[ending]


def install_fixture(tmp_path: Path, systemd: str = "running") -> tuple[Path, Path, dict[str, str]]:
    """A warmd checkout, a repository, and stub `jj` and `systemctl` commands for install.sh on the local machine."""
    code, repo, bins, home = tmp_path / "code", make_repo(tmp_path / "repo"), tmp_path / "bin", tmp_path / "home"
    for path in ("install.sh", "bin/warmd", "systemd/warmd@.service"):
        (code / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, code / path)
    bins.mkdir()
    home.mkdir()
    # The STUB_JJ_* variables set each command's output or exit code; by default the checkout sits at GitHub's main.
    (bins / "jj").write_text('#!/bin/sh\ncase "$1" in\n'
                             "  file) find . -type f ! -name .boxrun-files | sed 's|^\\./||' ;;\n"
                             '  git) exit "${STUB_JJ_FETCH_EXIT:-0}" ;;\n'
                             '  diff) printf "%s" "${STUB_JJ_DIFF:-}"; exit "${STUB_JJ_DIFF_EXIT:-0}" ;;\n'
                             '  log) case "$*" in *main@origin*) echo "${STUB_JJ_GITHUB_MAIN:-0123abcd}" ;;\n'
                             '         *short*) echo "0123abcd the main commit" ;; *) echo 0123abcd ;; esac ;;\n'
                             '  *) exit 2 ;;\nesac\n')
    (bins / "systemctl").write_text(f'#!/bin/sh\n[ "$2" = is-system-running ] && {{ echo {systemd}; exit 0; }}\n'
                                    f'[ "$2" = restart ] && find "$HOME/.local/state/warmd/toy/tree" -type f | sort > "{tmp_path}/at_restart"\nexit 0\n')
    for stub in bins.iterdir():
        stub.chmod(0o755)
    return code, repo, {**os.environ, "HOME": str(home), "PATH": f"{bins}:{os.environ['PATH']}"}


def test_install_copies_the_code_and_tree_before_it_restarts_the_unit(tmp_path: Path) -> None:
    """Regression: install restarted the unit before the tree held a newly hashed file, so the daemon crash-looped."""
    code, repo, env = install_fixture(tmp_path)
    home = Path(env["HOME"])
    subprocess.run(["bash", str(code / "install.sh"), "laptop", str(repo)], check=True, env=env, capture_output=True, timeout=30)
    assert f"{home}/.local/state/warmd/toy/tree/{HASHED[1]}" in (tmp_path / "at_restart").read_text().split()
    unit = (home / ".config" / "systemd" / "user" / "warmd@.service").read_text()
    assert "Slice=background.slice" in unit and "MemoryHigh=18G" in unit
    assert (home / ".local" / "share" / "warmd" / "bin" / "warmd").is_file() and (home / ".local" / "bin" / "warmd").is_symlink()
    with open(home / ".local" / "state" / "warmd" / "toy" / "lock") as lock:
        for _ in range(50):  # the lock holder ends a moment after install exits
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        else:
            pytest.fail("install left the client lock held")


def test_install_names_the_main_commit_it_installs(tmp_path: Path) -> None:
    code, repo, env = install_fixture(tmp_path)
    done = subprocess.run(["bash", str(code / "install.sh"), "laptop", str(repo)], check=True, env=env, capture_output=True, text=True, timeout=30)
    assert "install: warmd 0123abcd the main commit on laptop\n" in done.stdout


@pytest.mark.parametrize(("stub", "refusal"), [
    ({"STUB_JJ_DIFF": "M src/gate.jl\n"}, "{code} differs from main;"),
    ({"STUB_JJ_DIFF_EXIT": "1"}, "jj diff failed in {code}"),
    ({"STUB_JJ_FETCH_EXIT": "1"}, "jj git fetch failed in {code}"),
    ({"STUB_JJ_GITHUB_MAIN": "4567efab"}, "main 0123abcd differs from main@origin 4567efab"),
])
def test_install_off_githubs_main_changes_nothing(tmp_path: Path, stub: dict[str, str], refusal: str) -> None:
    """Regression: install ran from a default workspace on an old commit, so every box got that old warmd.
    A failed jj call must refuse too: `set -e` passes a failed `$(...)` inside `[ ]`."""
    code, repo, env = install_fixture(tmp_path)
    done = subprocess.run(["bash", str(code / "install.sh"), "laptop", str(repo)], env={**env, **stub}, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and f"install: {refusal.format(code=code)}" in done.stderr
    assert not (Path(env["HOME"]) / ".local").exists() and not (tmp_path / "at_restart").exists()


def test_install_replaces_the_code_whole(tmp_path: Path) -> None:
    """A file deleted from warmd must leave the installed copy, or the code hash would count it."""
    code, repo, env = install_fixture(tmp_path)
    stale = Path(env["HOME"]) / ".local" / "share" / "warmd" / "src" / "deleted.jl"
    stale.parent.mkdir(parents=True)
    stale.write_text("")
    subprocess.run(["bash", str(code / "install.sh"), "laptop", str(repo)], check=True, env=env, capture_output=True, timeout=30)
    assert not stale.exists()


def test_install_leaves_everything_alone_while_a_client_holds_the_lock(tmp_path: Path) -> None:
    """Regression: install copied a tree under a running job."""
    code, repo, env = install_fixture(tmp_path)
    lock = Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy" / "lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = subprocess.run(["bash", str(code / "install.sh"), "laptop", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "holds" in done.stderr and "unbound" not in done.stderr
    assert not (tmp_path / "at_restart").exists() and not (Path(env["HOME"]) / ".local" / "share" / "warmd").exists()


@pytest.mark.parametrize(("soft", "priority"), [(0, []), (19, []), (20, ["nice", "-n", "19"]), (31, ["nice", "-n", "19"]), (resource.RLIM_INFINITY, ["nice", "-n", "19"])])
def test_the_loop_starts_at_nice_19_only_where_the_server_can_renice_to_0(monkeypatch: pytest.MonkeyPatch, soft: int, priority: list[str]) -> None:
    """Regression: on box-mac (RLIMIT_NICE 0) the loop's daemon kept nice 19, and every run printed the priority fault."""
    monkeypatch.setattr(warmd.resource, "getrlimit", lambda limit: (soft, soft) if limit == resource.RLIMIT_NICE else resource.getrlimit(limit))
    assert warmd.start_priority() == priority


def test_the_loop_restarts_through_its_installed_copy_and_keeps_its_lock(state: Path, tmp_path: Path) -> None:
    """Regression: install replaced the loop, but the running loop kept its old body and crash-looped the daemon."""
    code = tmp_path / "code"
    (code / "bin").mkdir(parents=True)
    text = CLIENT.read_text()
    marker = f'Path("{state}/reinstalled").touch()\n'
    # The first daemon start installs a new copy as rsync does: a new file renamed over the old one.
    first_daemon = f'def daemon(name):\n    Path("{code}/bin/next").write_text(NEW)\n    Path("{code}/bin/next").rename(Path("{code}/bin/warmd"))\n    return 0\n'
    later_daemon = f'def daemon(name):\n    Path("{state}/restarted").touch()\n    time.sleep(30)\n    return 0\n'
    new = text.replace("def daemon(name: str) -> int:", later_daemon + "\ndef old_daemon(name: str) -> int:").replace('if __name__ == "__main__":', marker + 'if __name__ == "__main__":')
    old = text.replace("def daemon(name: str) -> int:", first_daemon + "\ndef old_daemon(name: str) -> int:").replace("CODE = Path(", f"NEW = {new!r}\nCODE = Path(")
    (code / "bin" / "warmd").write_text(old)
    env = {**os.environ, "WARMD_STATE": str(state), "WARMD_RESTART_SECONDS": "0"}
    loop = subprocess.Popen([sys.executable, str(code / "bin" / "warmd"), "loop", "toy"], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        for _ in range(100):
            if (state / "restarted").exists() or loop.poll() is not None:
                break
            time.sleep(0.1)
        assert (state / "reinstalled").exists(), "the loop did not restart through its installed copy"
        assert (state / "restarted").exists(), "the restarted loop lost its lock"
        # A second loop is refused, even when told to reuse an unrelated descriptor.
        for extra in ({}, {"WARMD_LOOP_FD": "0"}):
            second = subprocess.run([str(CLIENT), "loop", "toy"], env={**env, **extra}, capture_output=True, text=True, timeout=10)
            assert second.returncode == 1 and "another warmd loop" in second.stderr
    finally:
        os.killpg(loop.pid, signal.SIGKILL)
        loop.wait()


def test_the_daemon_never_starts_a_julia_process() -> None:
    """Regression: GPU items ran in a child julia, which compiled cold on every run."""
    code = {path.name: re.sub(r"#.*", "", path.read_text()) for path in (ROOT / "src").glob("*.jl")}  # comments may name `julia`
    assert [name for name, text in code.items() if re.search(r"julia_cmd|`julia\b", text)] == []


JULIA_TESTS = pytest.mark.skipif(os.environ.get("WARMD_JULIA_TESTS") != "1", reason="starts Julia daemons; set WARMD_JULIA_TESTS=1 inside a boxrun job")
LIVE_CONFIG = CONFIG + 'cpu_use_floor = 0.0\n'
LIVE_FILES = {
    "Toy/Project.toml": 'name = "Toy"\nuuid = "7d1f0a52-4f3c-4e2b-9a43-1c3a0b6f9e21"\nversion = "0.1.0"\n',
    "Toy/src/Toy.jl": "module Toy\nstruct Point\n    x::Int\nend\nnorm1(point::Point) = abs(point.x)\nend\n",
    "Toy/test/Project.toml": '[deps]\nTest = "8dfed614-e22c-5e08-85e1-65c5234f0b40"\nToy = "7d1f0a52-4f3c-4e2b-9a43-1c3a0b6f9e21"\n\n[sources]\nToy = {path = ".."}\n',
    "Toy/test/a_tests.jl": ('@testsetup module Points\nusing Toy\nconst ORIGIN = Toy.Point(0)\nend\n\n'
                            '@testitem "norm of the origin" setup = [Points] begin\n    @test Toy.norm1(Points.ORIGIN) == 0\nend\n\n'
                            '@testitem "norm of three" begin\n    @test Toy.norm1(Toy.Point(-3)) == 3\nend\n'),
    "Toy/test/gpu_tests.jl": '@testitem "needs the device" skip = !haskey(ENV, "TOY_GPU") begin\n    @test true\nend\n',
    "args.jl": 'println("ARGS ", join(bytes2hex.(codeunits.(ARGS)), ","), " ", basename(PROGRAM_FILE))\n',
    "fail.jl": 'println("before")\nlength(ARGS) > 0 ? exit(parse(Int, ARGS[1])) : error("asked to fail")\n',
    "modify.jl": 'ENV["WARMD_LEAK"] = "leaked"\ndelete!(ENV, "WARMD_TREE")\nempty!(ARGS)\n',
    "write.jl": 'write("relative_output.txt", "out")\n',
    "check.jl": 'println("ENV-CHECK ", get(ENV, "WARMD_LEAK", "absent"), " ", haskey(ENV, "WARMD_TREE"), " ", get(ENV, "WARMD_FIRST", "absent"))\n',
}



@pytest.fixture(scope="module")
def live() -> Iterator[tuple[Path, Path]]:
    """A toy repository and its daemon on 2 threads under `warmd loop`, which restarts it as a unit would."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as state_name, tempfile.TemporaryDirectory() as repo_name:
        state, repo = Path(state_name), Path(repo_name)
        for name, text in LIVE_FILES.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        (repo / "warmd.toml").write_text(LIVE_CONFIG)
        (repo / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *LIVE_FILES)))
        env = {**os.environ, "WARMD_STATE": str(state), "WARMD_THREADS": "2", "WARMD_RESTART_SECONDS": "1"}
        with open(state / "loop.log", "w") as log:
            loop = subprocess.Popen([str(CLIENT), "loop", "toy"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield state, repo
        finally:
            os.killpg(loop.pid, signal.SIGKILL)
            loop.wait()
            print((state / "loop.log").read_text()[-4000:])


def live_client(live: tuple[Path, Path], *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    state, repo = live
    return subprocess.run([str(CLIENT), *args], cwd=repo, capture_output=True, text=True, timeout=1200,
                          env={**{k: v for k, v in os.environ.items() if k not in ("TOY_GPU", "WARMD_TREE")}, "WARMD_STATE": str(state),
                               "WARMD_WAIT_SECONDS": "900", "OMP_NUM_THREADS": "2", **env})


ARGUMENTS = ["a b", "", 'c"d', "e\\f", "it's", '\\"', "line\nbreak", "cr\rx", "tab\tx", "\u00fcn\u00ef", "''", '""', " lead", "trail ", "\\n"]


@contextmanager
def own_daemon(repo: Path, files: dict[str, str], config: str) -> Iterator[Path]:
    """Write `files` and `config` into `repo`, and run a daemon for it under its own `warmd loop`; yield its state."""
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    (repo / "warmd.toml").write_text(config)
    (repo / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *files)))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as state_name:
        state = Path(state_name)
        env = {**os.environ, "WARMD_STATE": str(state), "WARMD_THREADS": "2", "WARMD_RESTART_SECONDS": "1"}
        with open(state / "loop.log", "w") as log:
            loop = subprocess.Popen([str(CLIENT), "loop", "toy"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield state
        finally:
            os.killpg(loop.pid, signal.SIGKILL)
            loop.wait()


@JULIA_TESTS
def test_a_live_script_suite_without_preload_runs_warm_twice(tmp_path: Path) -> None:
    """Regression: a script-mode daemon without `preload` never loaded its package, so every run failed the Revise gate
    ("Revise tracks no package file") and exited 77. Then the sync deleted the
    untracked manifest the start resolved, so a test dependency the start did not load failed to load."""
    repo = tmp_path / "repo"
    # Extra loads only in the run, through the manifest the daemon's start resolved: the repository tracks none.
    extra = 'name = "Extra"\nuuid = "0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a10"\nversion = "0.1.0"\n'
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") and not name.endswith("_tests.jl")},
             "Toy/test/Project.toml": LIVE_FILES["Toy/test/Project.toml"].replace("\n\n[sources]\n", '\nExtra = "0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a10"\n\n[sources]\nExtra = {path = "../../Extra"}\n'),
             "Extra/Project.toml": extra, "Extra/src/Extra.jl": "module Extra\nthree() = 3\nend\n",
             "Toy/test/runtests.jl": 'using Test, Toy, Extra\n@testset "norm" begin\n    @test Toy.norm1(Toy.Point(-2)) == 2\n    @test Extra.three() == 3\nend\n'}
    config = CONFIG.replace('mode = "testitems"\ndir = "test"\n', 'mode = "script"\nentry = "test/runtests.jl"\n')
    with own_daemon(repo, files, config) as state:
        runs = [live_client((state, repo), "test") for _ in range(2)]
        log = (state / "loop.log").read_text()[-4000:]
    assert [run.returncode for run in runs] == [0, 0], "".join(run.stdout + run.stderr for run in runs) + log
    assert not any("restarting" in run.stderr for run in runs), runs[1].stderr


RANDOM = 'Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"\n'
# Each broken tree, by the problem its start must name: files over the toy's, and the config lines before LIVE_CONFIG.
BROKEN_TREES = {
    "package NoSuchPackage failed to load": ({"Toy/bench/Project.toml": '[deps]\nNoSuchPackage = "5b7e3c1a-2d4f-4e6a-8b9c-0d1e2f3a4b5c"\n'}, 'preload = ["bench"]\n'),
    "extension ToyRandomExt of Toy failed to load": ({
        "Toy/Project.toml": LIVE_FILES["Toy/Project.toml"] + "\n[weakdeps]\n" + RANDOM + '\n[extensions]\nToyRandomExt = "Random"\n',
        "Toy/ext/ToyRandomExt.jl": 'module ToyRandomExt\nusing Toy, Random\n__init__() = error("broken extension")\nend\n',
        "Toy/bench/Project.toml": "[deps]\n" + RANDOM,
    }, 'preload = ["bench"]\n'),
    "the startup code failed: LoadError: broken startup": ({}, 'startup = "error(\\"broken startup\\")"\n'),
}


@JULIA_TESTS
@pytest.mark.parametrize("problem", BROKEN_TREES)
def test_a_live_start_that_fails_to_load_a_package_or_an_extension_fails_the_waiting_client(tmp_path: Path, problem: str) -> None:
    """Regression: a start whose extension failed to load served without it. A failed preload too."""
    repo, (broken, config) = tmp_path / "repo", BROKEN_TREES[problem]
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"}, **broken}
    with own_daemon(repo, files, config + LIVE_CONFIG) as state:
        done = live_client((state, repo), "run", "args.jl")
        log = (state / "loop.log").read_text()[-4000:]
    assert done.returncode == 79 and problem in done.stderr and "warmd ready" not in log, done.stdout + done.stderr + log


@JULIA_TESTS
def test_a_live_run_that_leaves_an_extension_failed_fails_and_the_next_run_starts_cold(tmp_path: Path) -> None:
    """Regression: an extension that a run's load triggered failed only into the daemon log, as MooncakeCUDAExt can.
    Its parent lives outside the tree, so the gate must check every package's extensions."""
    repo, outside = tmp_path / "repo", tmp_path / "Outside"
    trigger = 'Trigger = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\n'
    (outside / "src").mkdir(parents=True)
    (outside / "ext").mkdir()
    (outside / "Project.toml").write_text('name = "Outside"\nuuid = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\nversion = "0.1.0"\n\n[weakdeps]\n'
                                          + trigger + '\n[extensions]\nOutsideTriggerExt = "Trigger"\n')
    (outside / "src" / "Outside.jl").write_text("module Outside\nend\n")
    (outside / "ext" / "OutsideTriggerExt.jl").write_text('module OutsideTriggerExt\nusing Outside, Trigger\n__init__() = error("broken extension")\nend\n')
    test_project = ('[deps]\nOutside = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\n' + trigger + LIVE_FILES["Toy/test/Project.toml"].removeprefix("[deps]\n")
                    + f'Outside = {{path = "{outside}"}}\nTrigger = {{path = "../../Trigger"}}\n')
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"},
             "Toy/test/Project.toml": test_project, "Trigger/Project.toml": 'name = "Trigger"\nuuid = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\nversion = "0.1.0"\n',
             "Trigger/src/Trigger.jl": "module Trigger\nend\n", "trigger.jl": 'using Outside, Trigger\nprintln("loaded")\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        runs = [live_client((state, repo), "run", script) for script in ("trigger.jl", "args.jl")]
        log = (state / "loop.log").read_text()[-4000:]
    every = "".join(run.stdout + run.stderr for run in runs) + log
    assert [run.returncode for run in runs] == [1, 0], every
    assert "loaded" in runs[0].stdout and "warmd: the run fails: extension OutsideTriggerExt of Outside failed to load" in runs[0].stdout + runs[0].stderr, every
    assert "A cold start loads each failed extension again" in runs[1].stderr, every


@JULIA_TESTS
def test_a_live_run_writes_a_relative_output_into_the_job_directory(live: tuple[Path, Path]) -> None:
    """Regression: warmd ran scripts in its tree, so a relative output path wrote into home."""
    state, repo = live
    done = live_client(live, "run", "write.jl")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (repo / "relative_output.txt").read_text() == "out" and not (state / "toy" / "tree" / "relative_output.txt").exists()


@JULIA_TESTS
def test_a_live_run_gets_its_arguments_exactly(live: tuple[Path, Path]) -> None:
    done = live_client(live, "run", "args.jl", *ARGUMENTS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == f"ARGS {','.join(argument.encode().hex() for argument in ARGUMENTS)} args.jl\n"


@JULIA_TESTS
@pytest.mark.parametrize(("args", "code"), [([], 1), (["3"], 3), (["0"], 0)])
def test_a_live_run_exits_with_its_code(live: tuple[Path, Path], args: list[str], code: int) -> None:
    done = live_client(live, "run", "fail.jl", *args)
    # The script's stdout and stderr reach the client's stdout in the order the script wrote them.
    assert (done.returncode, done.stdout.startswith("before\n")) == (code, True), done.stdout + done.stderr
    assert ("asked to fail" in done.stdout) == (code == 1), done.stdout


@JULIA_TESTS
def test_a_live_run_leaves_no_environment_behind(live: tuple[Path, Path]) -> None:
    """A script's environment changes, and the client's own variables, must not reach a later client."""
    assert live_client(live, "run", "modify.jl", WARMD_FIRST="1").returncode == 0
    done = live_client(live, "run", "check.jl")
    assert "ENV-CHECK absent true absent" in done.stdout, done.stdout + done.stderr


@JULIA_TESTS
def test_a_live_suite_rebuilds_a_setup_that_names_a_redefined_type(live: tuple[Path, Path]) -> None:
    """Regression: a cached setup kept the old struct, so its item failed until a cold restart."""
    state, repo = live
    first = live_client(live, "test")
    pid = client(state, repo, "status").stdout.split()[1]
    source = repo / "Toy" / "src" / "Toy.jl"
    source.write_text(source.read_text().replace("    x::Int\nend", "    x::Int\n    y::Int\nend\nPoint(x::Int) = Point(x, 0)").replace("abs(point.x)", "abs(point.x) + abs(point.y)"))
    second = live_client(live, "test")
    assert first.returncode == 0 and "WARMD-SKIP 1 of 3 items: TOY_GPU unset: pass --gpu" in first.stdout, first.stdout + first.stderr
    assert second.returncode == 0 and "rebuilt the cached test modules" in second.stdout and "Points.ORIGIN" in second.stdout, second.stdout + second.stderr
    assert client(state, repo, "status").stdout.split()[1] == pid, "the daemon restarted"


@JULIA_TESTS
def test_a_live_run_of_only_skipped_items_fails_and_says_why(live: tuple[Path, Path]) -> None:
    """Regression: GPU items run without --gpu all skipped, and the run passed with no test."""
    skipped = live_client(live, "test", "Toy/test/gpu_tests.jl")
    on_gpu = live_client(live, "test", "--gpu", "Toy/test/gpu_tests.jl")
    assert skipped.returncode == 1 and "TOY_GPU unset: pass --gpu" in skipped.stdout and "every selected item skipped" in skipped.stdout, skipped.stdout
    assert on_gpu.returncode == 0, on_gpu.stdout + on_gpu.stderr


@JULIA_TESTS
def test_a_live_daemon_restarts_for_a_hashed_file(live: tuple[Path, Path]) -> None:
    state, repo = live
    pid = client(state, repo, "status").stdout.split()[1]
    project = repo / "Toy" / "test" / "Project.toml"
    project.write_text(project.read_text() + "\n")
    done = live_client(live, "run", "args.jl")
    assert done.returncode == 0 and "a hashed file changed" in done.stderr, done.stdout + done.stderr
    assert client(state, repo, "status").stdout.split()[1] != pid


@JULIA_TESTS
def test_a_live_daemon_restarts_after_edits_revise_cannot_apply(live: tuple[Path, Path]) -> None:
    """A syntax error fails the revision, then the cold start's precompile; the fixed file serves again."""
    state, repo = live
    source = repo / "Toy" / "src" / "Toy.jl"
    good = source.read_text()
    source.write_text(good + "norm2(point::Point) = (\n")
    try:
        broken = live_client(live, "run", "args.jl")
    finally:
        source.write_text(good)  # later tests share the daemon
    assert broken.returncode == 79 and "Revise could not apply the edits" in broken.stderr and "precompile failed" in broken.stderr, broken.stderr
    fixed = live_client(live, "run", "args.jl")
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr


@JULIA_TESTS
def test_a_live_stop_ends_the_daemon_and_the_loop_starts_another(live: tuple[Path, Path]) -> None:
    state, repo = live
    pid = client(state, repo, "status").stdout.split()[1]
    assert client(state, repo, "stop").returncode == 0
    assert live_client(live, "run", "args.jl").returncode == 0
    status = client(state, repo, "status").stdout
    assert status.split()[1] != pid and "supervised, idle" in status, status


@JULIA_TESTS
@pytest.mark.skipif(resource.getrlimit(resource.RLIMIT_NICE)[0] < 20, reason="this box's RLIMIT_NICE forbids a renice to 0")
def test_the_daemon_restores_normal_priority_after_a_niced_start() -> None:
    """The loop starts the daemon at nice 19 for its warm-up; client runs hold every core and need normal priority."""
    nices = 'sort(unique(Int[ccall(:getpriority, Cint, (Cint, Cuint), 0, parse(Cuint, task)) for task in readdir("/proc/self/task")]))'
    script = f"using WarmDaemon; println({nices}); WarmDaemon.normal_priority!(); println({nices})"
    done = subprocess.run(["nice", "-n", "19", "julia", "--startup-file=no", "-t2", f"--project={ROOT}", "-e", script], capture_output=True, text=True, timeout=600)
    before, after = done.stdout.splitlines()
    # `nice -n 19` adds to the caller's nice value, which may be negative.
    assert before != "[0]" and after == "[0]", done.stdout + done.stderr
