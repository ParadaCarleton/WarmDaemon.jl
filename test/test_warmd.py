"""Tests of the warmd client and daemon start. From the repository root:
uv run --no-project --with pytest --with hypothesis pytest -c /dev/null test/test_warmd.py
Tests that start Julia run only with WARMD_JULIA_TESTS=1."""
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import os
import plistlib
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "bin" / "warmd"
sys.dont_write_bytecode = True  # a cache file in bin/ would reach the installed copy
loader = importlib.machinery.SourceFileLoader("warmd", str(CLIENT))
warmd = importlib.util.module_from_spec(importlib.util.spec_from_loader("warmd", loader))
loader.exec_module(warmd)
CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()  # macOS has no CPU affinity
lock_spec = importlib.util.spec_from_file_location("wait_lock", CLIENT.with_name("wait_lock.py"))
assert lock_spec is not None and lock_spec.loader is not None
wait_lock = importlib.util.module_from_spec(lock_spec)
lock_spec.loader.exec_module(wait_lock)

CONFIG = """name = "toy"
package = "Toy"
project = "test"
hashed = ["Toy/Project.toml", "Toy/test/Project.toml"]

[test]
mode = "testitems"
dir = "test"
"""
HASHED = ("Toy/Project.toml", "Toy/test/Project.toml")
SCRIPT = "hello.jl"
# Variables that set the daemon's thread count; a test inside a boxrun job inherits OMP_NUM_THREADS.
THREAD_VARIABLES = ("WARMD_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT")


def test_usage_lists_the_full_suite_map_command_separately(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        warmd.main([])
    assert stopped.value.code == 64
    forms = [line.strip() for line in capsys.readouterr().err.splitlines() if "warmd test" in line]
    assert forms == ["warmd test [--gpu-only] [--all] [FILES...]", "warmd test [--all] --write-map DIR"]


@pytest.fixture
def state() -> Iterator[Path]:
    """A short WARMD_STATE: a unix socket path allows about 100 characters."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as name:
        yield Path(name)


def make_repo(root: Path, config: str = CONFIG) -> Path:
    """A boxrun job directory: warmd.toml, the hashed files, a script and the `.boxrun-files` list of them."""
    for name in HASHED:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"# {name}\n")
    (root / "warmd.toml").write_text(config)
    (root / SCRIPT).write_text("")
    (root / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *HASHED, SCRIPT)))
    return root


def client(state: Path, cwd: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(CLIENT), *args], cwd=cwd, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "2", **env})


def start(state: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run `warmd daemon toy` for at most 8 s, as its supervisor starts it."""
    return subprocess.run([str(CLIENT), "daemon", "toy"], capture_output=True, text=True, timeout=8,
                          env={**{k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES}, "WARMD_STATE": str(state), "WARMD_SUPERVISED": "1", **env})


def test_a_daemon_started_outside_its_supervisor_fails_and_keeps_the_socket(state: Path) -> None:
    """Regression: a daemon started from a terminal took the socket and served boxrun jobs outside the unit's memory cap."""
    make_repo(state / "toy" / "tree")
    (state / "toy" / "sock").write_text("")
    done = start(state, WARMD_SUPERVISED="")
    assert done.returncode == 64 and "only under its systemd unit" in done.stderr and (state / "toy" / "sock").exists()


def test_a_second_daemon_fails_and_keeps_the_first_ones_socket(state: Path) -> None:
    make_repo(state / "toy" / "tree")
    (state / "toy" / "sock").write_text("")
    with open(state / "toy" / "daemon.lock", "a") as first:
        fcntl.flock(first, fcntl.LOCK_EX)
        done = start(state, WARMD_THREADS="2")
    assert done.returncode == 76 and "already runs" in done.stderr and (state / "toy" / "sock").exists()


def test_the_server_holds_the_daemon_lock_after_its_supervisor_dies(state: Path, tmp_path: Path) -> None:
    """Keep the old server's socket when its launcher exits before it does."""
    home = warmd.Home(state / "toy")
    make_repo(home.tree)
    path = fake_julia(tmp_path, '[[ $* == *serve* ]] || exit 0\n'
                     'touch "$WARMD_SOCKET" "$WARMD_STATUS"\n'
                     'if [[ $WARMD_FAKE_SERVER_HOLD == 1 ]]; then exec sleep 30; fi\n')
    supervisor = subprocess.Popen([str(CLIENT), "daemon", "toy"], env={**{k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES},
                                  "WARMD_STATE": str(state), "WARMD_SUPERVISED": "1", "WARMD_THREADS": "2", "PATH": path,
                                  "WARMD_FAKE_SERVER_HOLD": "1"},
                                  start_new_session=True)
    try:
        deadline = time.monotonic() + 8
        while not home.status.exists() and supervisor.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert home.status.exists(), "the fake server never started"
        supervisor.kill()
        supervisor.wait(timeout=8)
        assert warmd.daemon_alive(home)
        inode = home.sock.stat().st_ino
        refused = start(state, WARMD_THREADS="2", PATH=path, WARMD_FAKE_SERVER_HOLD="0")
        assert refused.returncode == 76 and home.sock.stat().st_ino == inode, refused.stderr
    finally:
        with suppress(ProcessLookupError):
            os.killpg(supervisor.pid, signal.SIGKILL)
        supervisor.wait(timeout=8)
    deadline = time.monotonic() + 8
    while warmd.daemon_alive(home) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not warmd.daemon_alive(home)


def process_state(pid: int) -> str:
    """The state letter of Linux process `pid`, or "" once it is gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return ""


def running(pid: int) -> bool:
    """Whether Linux process `pid` runs: neither gone nor a zombie."""
    return process_state(pid) not in ("", "Z")


def stopped_state(pid: int) -> bool:
    return process_state(pid) == "T"


@pytest.mark.parametrize("client_exited", [True, False])
def test_the_supervisor_kills_a_daemon_only_when_its_request_loses_the_client_lease(state: Path, tmp_path: Path, client_exited: bool) -> None:
    """Regression: a job that swapped the box outlived its client, and its daemon was too slow to end the job or exit.
    A live process with the client's pid, or a later client's lease, keeps no abandoned request alive."""
    home = warmd.Home(state / "toy")
    make_repo(home.tree)
    pid = os.getpid()
    with warmd.client_lease(home) as departed:
        assert warmd.client_holds_lease(home, departed)
    assert not warmd.client_holds_lease(home, departed)
    with warmd.client_lease(home) as current:
        lease = departed if client_exited else current
        path = fake_julia(tmp_path, '[[ $* == *serve* ]] || exit 0\n'
                          'touch "$WARMD_STATUS"\n'
                          f'printf "client_pid = {pid}\\nlease = \'{lease}\'\\nkill_seconds = 1.0\\n" > "$WARMD_JOB"\n'
                          # Off the supervisor's pipes: a child that holds them keeps `start` waiting past the server's exit.
                          f'sleep 30 > /dev/null 2>&1 & echo $! > {tmp_path / "child"}\n'
                          f'exec sleep {30 if client_exited else 4}\n')
        done = start(state, WARMD_THREADS="2", PATH=path)
    child = int((tmp_path / "child").read_text())
    try:
        if client_exited:
            assert done.returncode == 256 - signal.SIGKILL and f"client {pid} left" in done.stderr, done.stderr
            assert "and 1 process(es) below it" in done.stderr, done.stderr
            # The server's child gets SIGKILL too: a shell loop, unlike systemd, ends nothing a killed server left.
            deadline = time.monotonic() + 5
            while running(child):
                assert time.monotonic() < deadline, f"the server's child {child} outlived the kill"
                time.sleep(0.05)
        else:
            assert done.returncode == 0 and "SIGKILL" not in done.stderr, done.stderr
        assert not home.job.exists() and not home.status.exists()
    finally:
        with suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def fake_server(signals: list[str]) -> SimpleNamespace:
    """A server that records each signal it gets, by name."""
    return SimpleNamespace(pid=42, send_signal=lambda sent: signals.append(signal.Signals(sent).name), kill=lambda: signals.append("SIGKILL"))


@pytest.mark.parametrize("moved", ["before the scan", "during the scan", "during a scan that times out"])
def test_the_supervisor_spares_a_server_that_moved_to_the_next_request(state: Path, monkeypatch: pytest.MonkeyPatch, moved: str) -> None:
    """The stop freezes the request handoff, so a check after it sees a successor that took the server first. A scan
    never runs for a successor seen before it, and a scan that times out still leads to the second check."""
    expired = warmd.Job(client_pid=41, lease="old", kill_seconds=180.0)
    successor = warmd.Job(client_pid=42, lease="new", kill_seconds=180.0)
    signals: list[str] = []
    reads = iter([successor] if moved == "before the scan" else [expired, successor])
    monkeypatch.setattr(warmd, "read_job", lambda home: next(reads))

    def scan(pid: int, stopped: list[int]) -> bool:
        assert moved != "before the scan", "scanned the tree of a server that had moved on"
        if moved == "during a scan that times out":
            raise subprocess.TimeoutExpired(["ps"], 1)
        return True

    monkeypatch.setattr(warmd, "stop_tree", scan)
    assert not warmd.kill_abandoned_request(fake_server(signals), warmd.Home(state / "toy"), "toy", expired)
    assert signals == ["SIGSTOP", "SIGCONT"]


def test_supervisor_signals_before_it_writes_the_diagnostic(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A blocked supervisor log must not delay SIGKILL to the daemon."""
    job = warmd.Job(client_pid=41, lease="old", kill_seconds=180.0)
    signals: list[str] = []

    def report(*args: object, **kwargs: object) -> None:
        assert signals == ["SIGSTOP", "SIGKILL"]

    monkeypatch.setattr(warmd, "read_job", lambda home: job)
    monkeypatch.setattr(warmd, "stop_tree", lambda pid, stopped: True)
    monkeypatch.setattr(warmd, "print", report, raising=False)
    assert warmd.kill_abandoned_request(fake_server(signals), warmd.Home(state / "toy"), "toy", job)
    assert signals == ["SIGSTOP", "SIGKILL"]


@contextmanager
def stopped_root(inner: str) -> Iterator[subprocess.Popen[bytes]]:
    """A stopped bash, as a stopped server, whose child bash runs `inner`. End the whole tree on exit."""
    table = warmd.process_table  # the teardown lists the tree even after a test replaces the listing
    root = subprocess.Popen(["bash", "-c", f"bash -c {shlex.quote(inner)} & wait"])
    try:
        deadline = time.monotonic() + 5
        while not warmd.descendants(warmd.process_table(10), root.pid):
            assert time.monotonic() < deadline, "the child bash never started"
            time.sleep(0.01)
        os.kill(root.pid, signal.SIGSTOP)
        yield root
    finally:
        for pid in warmd.descendants(table(10), root.pid):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        root.kill()
        root.wait()


def test_stopping_the_tree_catches_a_child_forked_after_the_first_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A child that forks between a listing and its own stop must still end up stopped."""
    late = tmp_path / "late"
    with stopped_root(f"trap 'sleep 30 & echo $! > {late}' USR1; while :; do sleep 0.01; done") as root:
        listings = 0
        real_table = warmd.process_table

        def table(seconds: float) -> dict[int, warmd.ProcessRow]:
            nonlocal listings
            listings += 1
            listed = real_table(seconds)
            if listings == 1:  # fork once after this listing, before the child gets its SIGSTOP
                os.kill(warmd.descendants(listed, root.pid)[0], signal.SIGUSR1)
                deadline = time.monotonic() + 5
                while not late.exists() or not late.read_text().strip():
                    assert time.monotonic() < deadline, "the late child never started"
                    time.sleep(0.01)
            return listed

        monkeypatch.setattr(warmd, "process_table", table)
        stopped: list[int] = []
        warmd.stop_tree(root.pid, stopped)
        late_child = int(late.read_text())
        assert late_child in stopped and stopped_state(late_child) and listings >= 2


def test_a_listing_that_fails_is_tried_again_before_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first listing that fails under memory pressure must not leave the processes below the server running."""
    with stopped_root("sleep 30") as root:
        listings = 0
        real_table = warmd.process_table

        def table(seconds: float) -> dict[int, warmd.ProcessRow]:
            nonlocal listings
            listings += 1
            if listings == 1:
                raise OSError(12, "Cannot allocate memory")
            return real_table(seconds)

        child = warmd.descendants(real_table(10), root.pid)
        monkeypatch.setattr(warmd, "process_table", table)
        stopped: list[int] = []
        assert warmd.stop_tree(root.pid, stopped) and child and set(child) <= set(stopped)


def test_a_failed_listing_kills_the_processes_already_stopped(monkeypatch: pytest.MonkeyPatch, state: Path) -> None:
    """A stopped child left behind would hold its memory for good. The failure leaves the tree judged as it stands."""
    with stopped_root("sleep 30") as root:
        listings = 0
        real_table = warmd.process_table

        def table(seconds: float) -> dict[int, warmd.ProcessRow]:
            nonlocal listings
            listings += 1
            if listings == 2:
                raise subprocess.TimeoutExpired(["ps"], seconds)
            return real_table(seconds)

        child = warmd.descendants(real_table(10), root.pid)
        monkeypatch.setattr(warmd, "process_table", table)
        job = warmd.Job(client_pid=41, lease="old", kill_seconds=180.0)
        monkeypatch.setattr(warmd, "read_job", lambda home: job)
        assert warmd.kill_abandoned_request(root, warmd.Home(state / "toy"), "toy", job)
        deadline = time.monotonic() + 5
        while any(map(running, child)) or root.poll() is None:
            assert time.monotonic() < deadline, f"a stopped child {child} outlived the failed listing"
            time.sleep(0.01)
        assert child


def test_descendants_lists_every_generation_below_a_process(tmp_path: Path) -> None:
    script = f"sleep 30 & echo $! > {tmp_path / 'grandchild'}; wait"
    child = subprocess.Popen(["bash", "-c", f"bash -c {shlex.quote(script)} & wait"])
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "grandchild").exists() or not (tmp_path / "grandchild").read_text().strip():
            assert time.monotonic() < deadline, "the grandchild never started"
            time.sleep(0.05)
        table = warmd.process_table(10)
        below = warmd.descendants(table, child.pid)
        assert len(below) == 2 and int((tmp_path / "grandchild").read_text()) in below
        assert warmd.descendants(table, below[-1]) == []
    finally:
        for pid in warmd.descendants(warmd.process_table(10), child.pid):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        child.kill()
        child.wait()


def test_a_successor_has_its_own_expired_lease_deadline(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = warmd.Job(client_pid=41, lease="first", kill_seconds=180.0)
    successor = warmd.Job(client_pid=41, lease="successor", kill_seconds=180.0)
    observed = iter((first, successor, successor, successor))
    moments = iter((0.0, 179.0, 181.0, 359.0))
    polled: list[float] = []

    def wait(timeout: float | None = None) -> int:
        if timeout is None:
            return -signal.SIGKILL
        polled.append(timeout)
        raise subprocess.TimeoutExpired("warmd", timeout)

    def kill(server: subprocess.Popen[bytes], home: warmd.Home, name: str, job: warmd.Job) -> bool:
        assert job == successor and len(polled) == 4
        return True

    monkeypatch.setattr(warmd, "time", SimpleNamespace(monotonic=lambda: next(moments)))
    monkeypatch.setattr(warmd, "read_job", lambda home: next(observed))
    monkeypatch.setattr(warmd, "kill_abandoned_request", kill)
    assert warmd.supervise(SimpleNamespace(wait=wait), warmd.Home(state / "toy"), "toy") == -signal.SIGKILL


def repo_hash(repo: Path) -> str:
    return warmd.config_hash(repo)


def write_status(state: Path, tree_hash: str, threads: int, pid: int | None = None, image: str = "none", daemon: str = "toy") -> None:
    home = state / daemon
    home.mkdir(parents=True, exist_ok=True)
    (home / "status").write_text(f'hash = "{tree_hash}"\ncode_hash = "{warmd.code_hash()}"\npid = {pid or os.getpid()}\n'
                                 f'threads = {threads}\nimage = "{image}"\n')


def serve(state: Path, threads: int, tree_hash: str, requests: list[list[str]], replies: tuple[bytes, ...] = (),
          daemon: str = "toy", *, before_stop_reply: Callable[[], None] | None = None) -> socket.socket:
    """A fake daemon: it writes a status file and speaks DaemonMode. An end request is recorded as ["STOP"]; a runfile
    request as its lines, answered with the next of `replies`, then with an ACK, `hi` and exit code 0."""
    pending = list(replies)
    write_status(state, tree_hash, threads, daemon=daemon)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(state / daemon / "sock"))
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
                    if before_stop_reply is not None:
                        before_stop_reply()
                    with suppress(BrokenPipeError):  # the client may have given up
                        conn.sendall(b"DaemonMode::sync_end\n")
                elif mode == "DaemonMode::runfile":
                    requests.append([reader.readline().decode().rstrip("\n") for _ in range(3)])
                    conn.sendall(pending.pop(0) if pending else b"\x1eWARMD-ACK\nhi\nDaemonMode::end_ok\n")

    threading.Thread(target=loop, daemon=True).start()
    return server


def test_a_restart_waits_for_a_daemon_that_still_ends_its_last_job(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the old daemon finish cleanup, then use the daemon with the new settings."""
    home, connect = warmd.Home(state / "toy"), warmd.connect
    requests: list[list[str]] = []

    def end_slowly() -> None:
        """Publish the successor after cleanup takes longer than the old socket timeout."""
        time.sleep(0.6)
        write_status(state, "new", threads=2, pid=os.getppid())

    def connect_with_short_default(home: warmd.Home, timeout: float = 0.2) -> socket.socket:
        """Shorten the default to reproduce the former read timeout."""
        return connect(home, timeout)

    monkeypatch.setattr(warmd, "connect", connect_with_short_default)
    monkeypatch.setattr(warmd, "WAIT_SECONDS", 30)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with serve(state, 2, "old", requests, before_stop_reply=end_slowly):
        found = warmd.wait_for_daemon(home, "new")
    assert found.hash == "new" and found.pid == os.getppid()
    assert requests == [["STOP"]]


@pytest.mark.parametrize("command", ["run", "stop"])
def test_a_silent_daemon_holds_a_client_no_longer_than_its_wait(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """The daemon accepts the stop and never replies. Each client gives up at its own limit."""
    assert warmd.STOP_REPLY_SECONDS > 660  # the longest budget that a running daemon of an older version can have
    monkeypatch.chdir(make_repo(tmp_path))
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd, "WAIT_SECONDS" if command == "run" else "STOP_REPLY_SECONDS", 2)
    monkeypatch.setenv("WARMD_LANE", "main")
    released, started = threading.Event(), time.monotonic()
    with serve(state, 2, "old", [], before_stop_reply=released.wait):
        with pytest.raises(SystemExit) as stopped:
            if command == "run":
                warmd.wait_for_daemon(warmd.Home(state / "toy"), "new")
            else:
                warmd.stop()
        released.set()
    assert stopped.value.code == 73
    assert 1.5 < time.monotonic() - started < 10


@pytest.mark.parametrize("restart", [False, True])
def test_a_stop_timeout_exits_with_the_wait_code(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str], restart: bool) -> None:
    """Report a stop timeout as exit 73 from either client path."""
    monkeypatch.chdir(make_repo(tmp_path))
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setenv("WARMD_LANE", "main")
    found = warmd.Status(hash="old", code_hash="", pid=os.getpid(), threads=2, image="none")
    monkeypatch.setattr(warmd, "read_status", lambda home: found)

    def timed_out(home: warmd.Home, timeout: float = 30) -> socket.socket:
        """Simulate a socket timeout while stopping."""
        raise TimeoutError

    monkeypatch.setattr(warmd, "connect", timed_out)
    with pytest.raises(SystemExit) as stopped:
        if restart:
            warmd.wait_for_daemon(warmd.Home(state / "toy"), "new")
        else:
            warmd.stop()
    assert stopped.value.code == 73
    assert "timed out waiting for the daemon to stop" in capsys.readouterr().err


def arguments(request: list[str]) -> list[str]:
    """The wrapper arguments of a recorded runfile request, parsed as DaemonMode parses them."""
    return re.findall(r'"((?:[^"\\]|\\.)*)"|\'\'', request[2])


@dataclass(frozen=True)
class RunFields:
    """The fields of a recorded runfile request, as `parse_request` reads them."""
    kind: str
    client_pid: int
    lease: str
    environment: list[str]
    script_and_args: list[str]


def run_fields(request: list[str]) -> RunFields:
    fields = arguments(request)
    count = int(fields[1])
    environment = fields[2:2 + count]
    entries = dict(entry.split("=", maxsplit=1) for entry in environment)
    return RunFields(fields[0], int(entries["WARMD_CLIENT_PID"]), entries["WARMD_CLIENT_LEASE"], environment, fields[2 + count:])


@pytest.mark.parametrize("command", [["run", SCRIPT], ["test"], ["stop"]])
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
    (lambda text: text.replace('name = "toy"', 'name = "toy-side"'), "must not end with '-side'"),
    (lambda text: text.replace('mode = "testitems"', 'mode = "pytest"'), "test.mode must be one of"),
    (lambda text: text.replace('dir = "test"\n', ""), "test lacks dir"),
    (lambda text: text.replace('dir = "test"', 'dir = "test"\nentry = "runtests.jl"'), "unknown keys entry"),
    (lambda text: text + 'cpu_use_floor = "high"\n', "cpu_use_floor must be a float"),
])
def test_the_client_refuses_a_wrong_warmd_toml(state: Path, tmp_path: Path, edit, message: str) -> None:
    done = client(state, make_repo(tmp_path, edit(CONFIG)), "test")
    assert done.returncode == 64 and message in done.stderr, done.stderr


def test_sync_tree_copies_links_without_reading_their_targets(tmp_path: Path) -> None:
    """Regression: macOS's rsync refuses a link whose target is missing, so one such link failed every job on the Mac."""
    root, tree = tmp_path / "job", tmp_path / "tree"
    (root / "folder").mkdir(parents=True)
    tree.mkdir()
    (root / "folder/file").write_text("one")
    targets = {"dangling": "/nowhere/kit", "new/nested": "../folder/file", "linked_folder": "folder"}
    (root / "new").mkdir()
    for name, target in targets.items():
        (root / name).symlink_to(target)
    files = "\n".join(["folder/file", *targets]) + "\n"
    for _ in range(2):  # the second run meets its own links
        warmd.sync_tree(tree, files, root)
        assert {name: os.readlink(tree / name) for name in targets} == targets
        assert (tree / "folder/file").read_text() == "one" and not (tree / "folder/file").is_symlink()
    warmd.sync_tree(tree, "folder/file\n", root)
    assert not any((tree / name).is_symlink() for name in targets)
    assert (root / "folder/file").read_text() == "one"


def test_sync_tree_writes_only_the_files_that_changed(tmp_path: Path) -> None:
    """Revise reads a file whose time or inode moved, so an equal file keeps both and a changed one gets a new inode with a fresh time."""
    root, tree = tmp_path / "job", tmp_path / "tree"
    names = ("same.jl", "changed.jl", "now_runs", "deep/new.jl")
    (root / "deep").mkdir(parents=True)
    tree.mkdir()
    for name in names:
        (root / name).write_text("one")
    warmd.sync_tree(tree, "\n".join(names[:3]) + "\n", root)
    for name in names[:3]:
        os.utime(tree / name, (1_000_000_000, 1_000_000_000))
    before = {name: (tree / name).stat() for name in names[:3]}
    (root / "changed.jl").write_text("two")
    os.utime(root / "changed.jl", (1_000_000_000, 1_000_000_000))  # equal size and time: only the content tells them apart
    (root / "now_runs").chmod(0o755)
    with (tree / "changed.jl").open() as reader:
        warmd.sync_tree(tree, "\n".join(names) + "\n", root)
        assert reader.read() == "one", "a reader of the old file saw the new one"
    after = {name: (tree / name).stat() for name in names}
    assert [(after["same.jl"].st_ino, after["same.jl"].st_mtime)] == [(before["same.jl"].st_ino, before["same.jl"].st_mtime)]
    assert after["changed.jl"].st_ino != before["changed.jl"].st_ino and after["changed.jl"].st_mtime > 1_500_000_000
    assert {name: (tree / name).read_text() for name in names} == {"same.jl": "one", "changed.jl": "two", "now_runs": "one", "deep/new.jl": "one"}
    assert os.access(tree / "now_runs", os.X_OK) and not os.access(tree / "same.jl", os.X_OK)
    assert {path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file()} == set(names)


def test_sync_tree_opens_no_file_further_than_its_source(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    tree.mkdir()
    modes = {"open": 0o666, "open_script": 0o777, "private": 0o600, "private_script": 0o700}
    wanted = {"open": 0o644, "open_script": 0o755, "private": 0o600, "private_script": 0o700}
    for contents in ("new", "changed", "changed"):  # the last round changes modes alone
        for name, mode in modes.items():
            (root / name).write_text(contents)
            (root / name).chmod(mode)
        warmd.sync_tree(tree, "\n".join(modes) + "\n", root)
        assert {name: (tree / name).stat().st_mode & 0o777 for name in modes} == wanted
        assert (tree / "private").read_text() == contents
        if contents == "changed":
            for name in modes:
                (tree / name).chmod(0o644)


def test_an_interrupted_copy_leaves_a_private_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    tree.mkdir()
    (root / "private").write_text("one")
    (root / "private").chmod(0o600)

    def interrupted(source: Path, copy: Path) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(warmd, "match_mode", interrupted)
    with pytest.raises(KeyboardInterrupt):
        warmd.sync_tree(tree, "private\n", root)
    assert (tmp_path / "incoming").read_text() == "one" and (tmp_path / "incoming").stat().st_mode & 0o777 == 0o600
    assert not list(tree.iterdir())


def test_sync_tree_makes_an_empty_folder_for_a_submodule(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    (root / "vendor").mkdir(parents=True)
    (root / "vendor/unlisted").write_text("one")
    tree.mkdir()
    warmd.sync_tree(tree, "vendor\n", root)
    assert [path.name for path in tree.rglob("*")] == ["vendor"]
    (tree / "vendor/Manifest.toml").write_text("resolved")
    warmd.sync_tree(tree, "vendor\n", root)
    assert (tree / "vendor/Manifest.toml").read_text() == "resolved"


def test_sync_tree_survives_an_interrupted_sync(tmp_path: Path) -> None:
    """A link that an interrupted sync left must not send the next file through it."""
    root, tree, outside = tmp_path / "job", tmp_path / "tree", tmp_path / "outside"
    root.mkdir()
    tree.mkdir()
    outside.write_text("untouched")
    (tmp_path / "incoming").symlink_to(outside)
    (root / ("x" * 255)).write_text("one")  # the longest name leaves no room for a suffix
    warmd.sync_tree(tree, "x" * 255 + "\n", root)
    assert (tree / ("x" * 255)).read_text() == "one" and outside.read_text() == "untouched"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["job", "outside", "tree"]


def test_sync_tree_fails_on_a_listed_file_that_is_missing(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    tree.mkdir()
    with pytest.raises(FileNotFoundError):
        warmd.sync_tree(tree, "gone.jl\n", root)


def test_sync_tree_replaces_a_path_whose_kind_changed(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    (tree / "was_folder").mkdir(parents=True)
    (tree / "was_folder/old").write_text("old")
    (tree / "file_from_folder/deep").mkdir(parents=True)
    (tree / "file_from_folder/deep/Manifest.toml").write_text("old environment")
    (tree / "was_file").write_text("old")
    (tree / "was_link").symlink_to("was_file")
    (tree / "moved_link").symlink_to("/old/target")
    (root / "was_folder").symlink_to("/new/target")
    (root / "was_file").symlink_to("/new/target")
    (root / "moved_link").symlink_to("/new/target")
    (root / "was_link").write_text("new")
    (root / "file_from_folder").write_text("new")
    warmd.sync_tree(tree, "was_folder\nwas_file\nmoved_link\nwas_link\nfile_from_folder\n", root)
    assert {os.readlink(tree / name) for name in ("was_folder", "was_file", "moved_link")} == {"/new/target"}
    assert (tree / "was_link").read_text() == "new" and not (tree / "was_link").is_symlink()
    assert (tree / "file_from_folder").read_text() == "new"


def test_sync_tree_removes_a_link_into_a_folder_it_cannot_read(tmp_path: Path) -> None:
    root, tree, closed = tmp_path / "job", tmp_path / "tree", tmp_path / "closed"
    for folder in (root, tree, closed):
        folder.mkdir()
    (root / "file").write_text("one")
    (tree / "old").symlink_to(closed / "inside")
    closed.chmod(0)
    try:
        warmd.sync_tree(tree, "file\n", root)
    finally:
        closed.chmod(0o700)
    assert [path.name for path in tree.iterdir()] == ["file"]


@pytest.mark.parametrize("old_is_link", [False, True])
def test_sync_tree_keeps_resolved_manifests_but_no_old_manifest_in_the_way(tmp_path: Path, old_is_link: bool) -> None:
    root, tree, outside = tmp_path / "job", tmp_path / "tree", tmp_path / "outside"
    (root / "Manifest.toml").mkdir(parents=True)
    (root / "Manifest.toml/nested").symlink_to("missing")
    tree.mkdir()
    outside.mkdir()
    (tree / "Manifest.toml").symlink_to(outside) if old_is_link else (tree / "Manifest.toml").write_text("old")
    (tree / "Manifest-v1.14.toml").symlink_to("missing")
    (tree / "JuliaManifest-v1.13.toml").write_text("resolved")
    warmd.sync_tree(tree, "Manifest.toml/nested\n", root)
    assert os.readlink(tree / "Manifest.toml/nested") == "missing" and not (tree / "Manifest.toml").is_symlink()
    assert not (tree / "Manifest-v1.14.toml").is_symlink()
    assert (tree / "JuliaManifest-v1.13.toml").read_text() == "resolved"
    assert not list(outside.iterdir())


@pytest.mark.parametrize("changed", ["warmd.toml", "lib/Toy/Project.toml", "lib/Toy/test/JuliaProject.toml"])
def test_sync_tree_drops_resolved_manifests_when_a_file_they_were_resolved_for_changes(tmp_path: Path, changed: str) -> None:
    """Invalidate the generated manifest when its inputs change.

    A manifest missing a new dependency can prevent the package from loading.
    """
    root, tree = tmp_path / "job", tmp_path / "tree"
    listed = ["warmd.toml", "lib/Toy/Project.toml", "lib/Toy/test/JuliaProject.toml", "lib/Toy/src/Toy.jl", "docs/Manifest.toml"]
    for name in listed:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(CONFIG if name == "warmd.toml" else "old")
    warmd.sync_tree(tree, "\n".join(listed) + "\n", root)
    resolved = tree / "lib/Toy/test/Manifest.toml"
    resolved.write_text("resolved")

    (root / "lib/Toy/src/Toy.jl").write_text("new")
    warmd.sync_tree(tree, "\n".join(listed) + "\n", root)
    assert resolved.read_text() == "resolved"

    (root / changed).write_text('julia = "fork"\n' + CONFIG if changed == "warmd.toml" else "new")
    warmd.sync_tree(tree, "\n".join(listed) + "\n", root)
    assert not resolved.exists()
    assert (tree / "docs/Manifest.toml").read_text() == "old", "the sync dropped a manifest that the repository tracks"


def test_sync_tree_keeps_manifests_when_config_edits_leave_the_julia_channel_alone(tmp_path: Path) -> None:
    root, tree = make_repo(tmp_path / "job"), tmp_path / "tree"
    (root / "docs").mkdir()
    (root / "docs/warmd.toml").write_text("old example")
    listed = (root / ".boxrun-files").read_text() + "docs/warmd.toml\n"
    warmd.sync_tree(tree, listed, root)
    resolved = tree / "Toy/test/Manifest.toml"
    resolved.write_text("resolved")

    (root / "warmd.toml").write_text("# A note about this daemon\n" + CONFIG)
    (root / "docs/warmd.toml").write_text("new example")
    warmd.sync_tree(tree, listed, root)
    assert resolved.read_text() == "resolved"


def test_sync_tree_drops_a_resolution_when_its_project_file_is_removed(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    (root / "Project.toml").write_text("[deps]\n")
    (root / "JuliaProject.toml").write_text('[compat]\njulia = "1.14"\n')
    warmd.sync_tree(tree, "Project.toml\nJuliaProject.toml\n", root)
    resolved = tree / "JuliaManifest.toml"
    resolved.write_text("resolved for JuliaProject.toml")

    (root / "JuliaProject.toml").unlink()
    warmd.sync_tree(tree, "Project.toml\n", root)
    assert not (tree / "JuliaProject.toml").exists()
    assert not resolved.exists()


def test_sync_tree_accepts_a_resolution_input_changed_to_a_dangling_link(tmp_path: Path) -> None:
    root, tree = tmp_path / "job", tmp_path / "tree"
    root.mkdir()
    tree.mkdir()
    (root / "Project.toml").symlink_to("missing")
    (tree / "Project.toml").write_text("old project")
    resolved = tree / "Manifest.toml"
    resolved.write_text("old resolution")
    warmd.sync_tree(tree, "Project.toml\n", root)
    assert not resolved.exists()
    assert os.readlink(tree / "Project.toml") == "missing"

    resolved.write_text("another resolution")
    warmd.sync_tree(tree, "Project.toml\n", root)
    assert resolved.read_text() == "another resolution"


def test_a_floor_may_be_an_integer(tmp_path: Path) -> None:
    assert warmd.read_config(make_repo(tmp_path, CONFIG + "cpu_use_floor = 1\n")).name == "toy"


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


@pytest.mark.parametrize(("override", "want"), [({"WARMD_THREADS": "3"}, "3"), ({}, str(CORES)),
                                                ({"OMP_NUM_THREADS": "2"}, str(CORES))])
def test_the_daemon_runs_and_precompiles_on_every_core_unless_told(state: Path, tmp_path: Path, override: dict[str, str], want: str) -> None:
    """The daemon takes every core of its box; its precompile and garbage collector use the same count."""
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, f'[[ $* == *serve* ]] && echo "$JULIA_NUM_PRECOMPILE_TASKS $ARGV" >> {tmp_path / "calls"} && touch "$WARMD_STATUS"\nexit 0')
    done = start(state, PATH=path, **override)
    assert done.returncode == 0, done.stderr
    server = (tmp_path / "calls").read_text().split()
    assert server[0] == server[server.index("-t") + 1] == want
    assert f"--gcthreads={want}" in server
    assert any(re.fullmatch(r"--heap-size-hint=[1-9][0-9]*M", argument) for argument in server)
    assert not (state / "toy" / "status").exists(), "the start left the status of a daemon that exited"


def test_the_daemon_keeps_its_machine_code_in_a_cache_of_its_own(state: Path, tmp_path: Path) -> None:
    """Another Julia process with a smaller limit would shrink a shared cache."""
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, f'[[ $* == *serve* ]] && echo "$JULIA_OBJCACHE_PATH $JULIA_OBJCACHE_CAPACITY" > {tmp_path / "cache"} && touch "$WARMD_STATUS" || printf 1.14.0-rc1.unknown+1dcfb39\nexit 0')
    done = start(state, PATH=path, JULIA_OBJCACHE_CAPACITY="1")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "cache").read_text().split() == [str(state / "objcache" / "1.14"), str(2 * 2**30)]


def test_a_request_leaves_the_clients_cache_settings_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The daemon's children read them, and a smaller limit would shrink the daemon's cache."""
    monkeypatch.setenv("JULIA_OBJCACHE_PATH", "/client/cache")
    monkeypatch.setenv("JULIA_OBJCACHE_CAPACITY", "1")
    assert b"JULIA_OBJCACHE" not in warmd.request_bytes(tmp_path, "run", "script.jl", [], "lease")


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_the_daemon_runs_the_configured_julia_channel(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    platform: str) -> None:
    make_repo(state / "toy" / "tree", 'julia = "fork"\n' + CONFIG)
    path = fake_julia(tmp_path, f'echo "$1" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd.sys, "platform", platform)
    monkeypatch.setattr(warmd, "memory_budget", lambda: 16 * 2**30)
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.setenv("WARMD_THREADS", "2")
    monkeypatch.setenv("PATH", path)

    assert warmd.daemon("toy") == 0
    assert set((tmp_path / "calls").read_text().split()) == {"+fork"}


def test_the_daemon_stacks_the_preload_environments_and_warmd(state: Path, tmp_path: Path) -> None:
    make_repo(state / "toy" / "tree", 'preload = ["benchmark"]\n' + CONFIG)
    path = fake_julia(tmp_path, f'echo "$JULIA_LOAD_PATH" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    assert start(state, WARMD_THREADS="2", PATH=path).returncode == 0
    tree = state / "toy" / "tree"
    assert (tmp_path / "calls").read_text().strip() == f"@:{tree / 'Toy' / 'benchmark'}:{ROOT}:@stdlib"


BUILD = "1.13.4+d10f2f4"
IMAGE_MANIFEST = 'manifest_format = "2.0"\n\n[[deps.Dep]]\ngit-tree-sha1 = "aaaa"\nversion = "1.0.0"\n\n[[deps.Printf]]\nversion = "1.11.0"\n'


def stamp_for(tree: Path, julia: str = BUILD) -> str:
    """An image stamp naming `julia` and a package `Dep`; it adds a Manifest that lists it to `tree`."""
    (tree / "Toy" / "Manifest.toml").write_text(IMAGE_MANIFEST)
    files = tree / ".boxrun-files"
    if "Toy/Manifest.toml" not in files.read_text().splitlines():
        files.write_text(files.read_text() + "Toy/Manifest.toml\n")
    return f'julia = "{julia}"\nmanifest = "Toy/Manifest.toml"\n\n[sources]\nDep = "aaaa"\nPrintf = ""\n'


def install(state: Path, stamp: str) -> Path:
    """Put an image file and `stamp` where the daemon `toy` looks, as a repository's install job does."""
    folder = state / "toy" / "image"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sysimage.so").write_text("image")
    (folder / "stamp.toml").write_text(stamp)
    return folder


def test_an_image_serves_a_tree_whose_manifest_lists_its_packages(state: Path, tmp_path: Path) -> None:
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    assert warmd.find_image(home, tree) == warmd.Image("none", None, "", "no system image installed")
    folder = install(state, stamp_for(tree))
    identity = hashlib.sha1(stamp_for(tree).encode()).hexdigest()
    assert warmd.find_image(home, tree) == warmd.Image(identity, folder.resolve() / "sysimage.so", BUILD, "")


@pytest.mark.parametrize(("edit", "moved"), [
    # Regression: a branch with one more package, or another Project.toml, started on Julia's default image.
    (lambda text: text + '\n[[deps.Extra]]\ngit-tree-sha1 = "cccc"\n', None),
    (lambda text: text.replace("[[deps.Dep]]", "[[deps.Other]]"), None),
    (lambda text: text.replace('"2.0"', '"2.1"'), None),
    (lambda text: text.split("\n\n", 1)[1].replace("[[deps.", "[["), None),
    (lambda text: text.split("\n\n", 1)[1].replace("[[deps.", "[[").replace("aaaa", "bbbb"), "Dep"),
    (lambda text: text.replace("aaaa", "bbbb"), "Dep"),
    (lambda text: text.replace('git-tree-sha1 = "aaaa"', 'path = "../Dep"'), "Dep"),
    (lambda text: text + 'git-tree-sha1 = "dddd"\n', "Printf"),
    (lambda text: text + '\n[[deps.Dep]]\ngit-tree-sha1 = "eeee"\n', "Dep"),
])
def test_only_another_source_of_an_image_package_rejects_the_image(state: Path, tmp_path: Path, edit: Callable[[str], str], moved: str | None) -> None:
    tree = make_repo(tmp_path / "tree")
    install(state, stamp_for(tree))
    (tree / "Toy" / "Manifest.toml").write_text(edit(IMAGE_MANIFEST))
    (tree / HASHED[0]).write_text('[deps]\nExtra = "u"\n')
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert (found.path is None) == (moved is not None)
    assert found.problem == ("" if moved is None else f"the image holds other versions of {moved}")


@pytest.mark.parametrize(("name", "project"), [
    ("Toy/Manifest-v1.13.toml", None),
    ("Toy/test/JuliaManifest-v1.13.toml", None),
    ("Toy/test/Custom.toml", 'manifest = "Custom.toml"\n'),
])
def test_an_image_checks_the_manifests_selected_by_the_project(
    state: Path, tmp_path: Path, name: str, project: str | None
) -> None:
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    install(state, stamp_for(tree))
    if project is not None:
        (tree / HASHED[1]).write_text(project)
    (tree / name).write_text(IMAGE_MANIFEST.replace("aaaa", "bbbb"))
    assert warmd.find_image(home, tree).problem == "the image holds other versions of Dep"


def test_an_image_from_another_os_is_ineligible_even_with_the_same_julia_build(state: Path, tmp_path: Path) -> None:
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    host_os = os.uname().sysname
    image_os = "Darwin" if host_os == "Linux" else "Linux"
    install(state, f'os = "{image_os}"\n' + stamp_for(tree))
    found = warmd.find_image(home, tree)
    assert found.identity == "none" and found.path is None
    assert found.problem == f"the system image was built for {image_os}, and this box runs {host_os}"

    native = install(state, f'os = "{host_os}"\n' + stamp_for(tree))
    assert warmd.find_image(home, tree).path == native.resolve() / "sysimage.so"


def test_the_side_lane_runs_on_the_main_lanes_image(state: Path, tmp_path: Path) -> None:
    tree = make_repo(tmp_path / "tree")
    folder = install(state, stamp_for(tree))
    identity = hashlib.sha1(stamp_for(tree).encode()).hexdigest()
    side = warmd.Home(state / "toy-side")
    assert side.image == folder
    assert warmd.find_image(side, tree) == warmd.Image(identity, folder.resolve() / "sysimage.so", BUILD, "")


def test_an_image_serves_a_tree_that_dropped_one_of_its_packages(state: Path, tmp_path: Path) -> None:
    """Regression: a tree without a package of the image started on no image when an extension could use the package."""
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    install(state, stamp_for(tree))
    host = '\n[[deps.Host]]\ngit-tree-sha1 = "ffff"\n\n    [deps.Host.extensions]\n    HostDepExt = "Dep"\n'
    (tree / "Toy/Manifest.toml").write_text(IMAGE_MANIFEST.replace("[[deps.Dep]]", "[[deps.Added]]") + host)
    assert warmd.find_image(home, tree).problem == ""
    assert warmd.find_image(home, tree).path is not None


@pytest.mark.parametrize(("package", "serves"), [("Dep", False), ("Outside", True)])
def test_an_image_declines_a_tree_with_preferences_of_an_image_package(state: Path, tmp_path: Path, package: str, serves: bool) -> None:
    tree = make_repo(tmp_path / "tree")
    install(state, stamp_for(tree))
    (tree / HASHED[1]).write_text(f'[preferences.{package}]\nfloattype = "f32"\n')
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert (found.path is not None) == serves and found.problem == ("" if serves else "the tree sets preferences of Dep, which an image ignores")


@pytest.mark.parametrize("name", ["LocalPreferences.toml", "JuliaLocalPreferences.toml"])
def test_an_image_declines_local_preferences_of_an_image_package(state: Path, tmp_path: Path, name: str) -> None:
    tree = make_repo(tmp_path / "tree", CONFIG.replace(', "Toy/test/Project.toml"', ""))
    install(state, stamp_for(tree))
    (tree / HASHED[1]).with_name(name).write_text('[Dep]\nfloattype = "f32"\n')
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert found.path is None
    assert found.problem == "the tree sets preferences of Dep, which an image ignores"


@pytest.mark.parametrize("contents", [None, b"\xff", b"not toml ="])
def test_an_image_declines_a_tree_without_a_readable_manifest(state: Path, tmp_path: Path, contents: bytes | None) -> None:
    tree = make_repo(tmp_path / "tree")
    install(state, stamp_for(tree))
    manifest = tree / "Toy" / "Manifest.toml"
    manifest.unlink() if contents is None else manifest.write_bytes(contents)
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert found.path is None and "the tree's environment cannot be read" in found.problem


@pytest.mark.parametrize(("name", "contents"), [
    ("Toy/Manifest.toml", 'manifest_format = "2.0"\ndeps = 42\n'),
    ("Toy/Manifest.toml", 'manifest_format = "2.0"\n[deps]\nDep = 42\n'),
    ("Toy/Project.toml", "preferences = 42\n"),
])
def test_an_image_rejects_invalid_environment_tables(state: Path, tmp_path: Path, name: str, contents: str) -> None:
    tree = make_repo(tmp_path / "tree")
    install(state, stamp_for(tree))
    (tree / name).write_text(contents)
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert found.path is None and "the tree's environment cannot be read" in found.problem


def test_an_install_during_a_start_leaves_the_start_its_image(
    state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    stamp = stamp_for(tree)
    first = install(state, stamp).rename(state / "toy" / "first").resolve()
    second = install(state, stamp_for(tree, "1.14.0+new")).rename(state / "toy" / "second").resolve()
    (second / "sysimage.so").write_text("new image")
    home.image.symlink_to(first.name)
    pending = home.root / "image.next"
    pending.symlink_to(second.name)
    read_bytes = Path.read_bytes

    def read_and_publish(path: Path) -> bytes:
        """Publish the next image after the launcher reads the first stamp."""
        text = read_bytes(path)
        if path in (first / "stamp.toml", home.image / "stamp.toml"):
            pending.replace(home.image)
        return text

    monkeypatch.setattr(Path, "read_bytes", read_and_publish)
    found = warmd.find_image(home, tree)
    assert home.image.resolve() == second
    assert found == warmd.Image(hashlib.sha1(stamp.encode()).hexdigest(), first / "sysimage.so", BUILD, "")
    assert found.path.read_text() == "image"


@pytest.mark.parametrize("link_target", ["image", "image-file"])
def test_a_bad_image_link_allows_a_default_image_start(state: Path, tmp_path: Path, link_target: str) -> None:
    tree, home = make_repo(tmp_path / "tree"), warmd.Home(state / "toy")
    home.root.mkdir()
    (home.root / "image-file").write_bytes(b"image")
    home.image.symlink_to(link_target)
    found = warmd.find_image(home, tree)
    assert found.identity == "none" and found.path is None
    assert f"invalid image path {home.image}" in found.problem


@pytest.mark.parametrize("stamp", ['julia = 1\nmanifest = "m"\n[sources]\n', 'manifest = "m"\n[sources]\n', 'julia = "x"\nmanifest = "m"\n[sources]\na = 1\n', 'julia = "x"\n[files]\n', "not toml =", "\xff"])
def test_a_malformed_stamp_serves_no_tree(state: Path, tmp_path: Path, stamp: str) -> None:
    tree = make_repo(tmp_path / "tree")
    install(state, stamp)
    found = warmd.find_image(warmd.Home(state / "toy"), tree)
    assert found.identity == "none" and found.path is None and "malformed image stamp" in found.problem


def image_start(state: Path, tmp_path: Path, built_by: str, *, linked: bool = False) -> tuple[subprocess.CompletedProcess[str], str, str]:
    """Start the daemon on a tree with an installed image, under a fake Julia of build `built_by`; return the start, the
    server's arguments and its WARMD_IMAGE."""
    tree = make_repo(state / "toy" / "tree")
    image_link = install(state, stamp_for(tree))
    if linked:
        folder = image_link.rename(image_link.with_name("image-first"))
        image_link.symlink_to(folder.name)
    body = (f'[[ $ARGV == *GIT_VERSION_INFO* ]] && {{ printf %s "{built_by}"; exit 0; }}\n'
            f'echo "$WARMD_IMAGE $ARGV" >> {tmp_path / "calls"}\n[[ $* == *serve* ]] && touch "$WARMD_STATUS"\nexit 0')
    done = start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, body))
    image, *arguments = (tmp_path / "calls").read_text().split()
    return done, " ".join(arguments), image


def test_a_daemon_holds_its_image_folder_while_it_serves(state: Path, tmp_path: Path) -> None:
    folder = install(state, stamp_for(make_repo(state / "toy" / "tree")))
    probe = f"""import fcntl, os
try:
    fcntl.flock(os.open({str(folder)!r}, os.O_RDONLY), fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("free")
except BlockingIOError:
    print("held")
"""
    probe_path = tmp_path / "lock probe.py"
    probe_path.write_text(probe)
    command = [sys.executable, str(probe_path)]
    during = tmp_path / "lock state"
    body = (f'[[ $ARGV == *GIT_VERSION_INFO* ]] && {{ printf %s "{BUILD}"; exit 0; }}\n'
            f'[[ $* == *serve* ]] && {{ {shlex.join(command)} > {shlex.quote(str(during))}; touch "$WARMD_STATUS"; }}\nexit 0')
    assert start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, body)).returncode == 0
    assert during.read_text() == "held\n"
    assert subprocess.run(command, capture_output=True, text=True, check=True).stdout == "free\n"


def test_a_daemon_pins_the_selected_image_before_the_julia_build_probe(
    state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = warmd.Home(state / "toy")
    folder = install(state, stamp_for(make_repo(home.tree))).rename(home.root / "image-first")
    home.image.symlink_to(folder.name)
    find_image = warmd.find_image

    def select(home: warmd.Home, tree: Path) -> warmd.Image:
        """Ensure an installer cannot publish a replacement during selection."""
        with (home.root / "images.lock").open("a") as publisher:
            with pytest.raises(BlockingIOError):
                fcntl.flock(publisher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return find_image(home, tree)

    def probe_build(_julia: list[str]) -> str:
        """Ensure an installer can publish again without pruning this generation."""
        with (home.root / "images.lock").open("a") as publisher:
            fcntl.flock(publisher, fcntl.LOCK_EX | fcntl.LOCK_NB)
            descriptor = os.open(folder, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(descriptor)
        return BUILD

    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd, "memory_budget", lambda: 16 * 2**30)
    monkeypatch.setattr(warmd, "find_image", select)
    monkeypatch.setattr(warmd, "julia_build", probe_build)
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.setenv("WARMD_THREADS", "2")
    monkeypatch.setenv("PATH", fake_julia(tmp_path, 'touch "$WARMD_STATUS"\nexit 0'))
    assert warmd.daemon("toy") == 0
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("linked", [False, True])
def test_the_daemon_starts_on_the_trees_image_when_its_julia_built_it(state: Path, tmp_path: Path, linked: bool) -> None:
    done, arguments, image = image_start(state, tmp_path, BUILD, linked=linked)
    folder = (state / "toy" / "image").resolve()
    assert done.returncode == 0 and f"--sysimage={folder / 'sysimage.so'}" in arguments
    assert image == hashlib.sha1((state / "toy" / "image" / "stamp.toml").read_bytes()).hexdigest()
    assert "without a system image" not in done.stderr


def test_no_client_syncs_between_the_choice_of_the_image_and_the_servers_record(state: Path, tmp_path: Path) -> None:
    """Regression: a tree synced in between ran on an image that was chosen for the tree before it."""
    tree = make_repo(state / "toy" / "tree")
    install(state, stamp_for(tree))
    lock, seen = state / "toy" / "sync.lock", tmp_path / "seen"
    body = (f'[[ $ARGV == *GIT_VERSION_INFO* ]] && {{ printf %s "{BUILD}"; exit 0; }}\n'
            f'flock --nonblock {lock} true && echo free >> {seen} || echo held >> {seen}\n'
            f'eval "exec $WARMD_SYNC_LOCK_FD>&-"\nflock --wait 20 {lock} true && echo free >> {seen} || echo held >> {seen}\n'
            'touch "$WARMD_STATUS"\nexit 0')
    done = start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, body))
    assert done.returncode == 0 and seen.read_text().split() == ["held", "free"], done.stderr


def test_the_daemon_starts_without_an_image_of_another_julia_and_says_so_once(state: Path, tmp_path: Path) -> None:
    done, arguments, image = image_start(state, tmp_path, "1.13.5+0000000")
    assert done.returncode == 0 and "--sysimage" not in arguments
    assert image == "rejected:" + hashlib.sha1((state / "toy" / "image" / "stamp.toml").read_bytes()).hexdigest()
    assert done.stderr.count("starting without a system image: the image was built by Julia 1.13.4+d10f2f4, and the daemon runs 1.13.5+0000000") == 1


def test_the_daemon_starts_without_an_image_when_none_is_installed_and_says_so_once(state: Path, tmp_path: Path) -> None:
    make_repo(state / "toy" / "tree")
    path = fake_julia(tmp_path, f'[[ $* == *serve* ]] && echo "$WARMD_IMAGE $ARGV" >> {tmp_path / "calls"} && touch "$WARMD_STATUS"\nexit 0')
    done = start(state, WARMD_THREADS="2", PATH=path)
    assert done.returncode == 0 and "--sysimage" not in (tmp_path / "calls").read_text() and (tmp_path / "calls").read_text().startswith("none ")
    assert done.stderr.count("starting without a system image: no system image installed") == 1


@pytest.mark.parametrize("threads", ["auto", "0", "-1"])
def test_the_daemon_needs_a_fixed_thread_count(state: Path, threads: str) -> None:
    done = start(state, WARMD_THREADS=threads)
    assert done.returncode == 2 and "thread count" in done.stderr


@pytest.mark.parametrize("code", [9, 0])
def test_the_daemon_leaves_a_fault_only_for_a_start_that_never_served(state: Path, tmp_path: Path, code: int) -> None:
    """A served exit (status written, then the client-left exit 4) clears the last fault and leaves none."""
    make_repo(state / "toy" / "tree")
    reason = f"code {code} before it served"
    done = start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, f"exit {code}"))
    assert done.returncode == 2 and reason in (state / "toy" / "fault").read_text(), done.stderr
    (tmp_path / "bin" / "julia").write_text('#!/usr/bin/env bash\n[[ $* == *serve* ]] && { touch "$WARMD_STATUS"; exit 4; }\nexit 0\n')
    done = start(state, WARMD_THREADS="2", PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert done.returncode == 4 and not (state / "toy" / "fault").exists(), done.stderr


def test_a_planned_restart_starts_the_next_server_at_once(state: Path, tmp_path: Path) -> None:
    """Regression: exit 3 waited systemd's 20 s RestartSec before the next start."""
    make_repo(state / "toy" / "tree")
    starts = tmp_path / "starts"
    body = (f'[[ $ARGV == *serve* ]] || exit 0; echo start >> {starts}; touch "$WARMD_STATUS"\n'
            f'[[ $(wc -l < {starts}) -lt 3 ]] && exit 3; exit 0')
    began = time.monotonic()
    done = start(state, WARMD_THREADS="2", PATH=fake_julia(tmp_path, body))
    assert done.returncode == 0 and starts.read_text().count("start") == 3, done.stderr
    assert done.stderr.count("planned restart") == 2 and not (state / "toy" / "fault").exists()
    assert time.monotonic() - began < 5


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


@pytest.mark.parametrize(("lane", "daemon", "install_args"), [("main", "toy", "BOX REPO"), ("side", "toy-side", "BOX REPO SIDE_THREADS")])
def test_a_client_without_a_daemon_stops_waiting(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                lane: str, daemon: str, install_args: str) -> None:
    elapsed = 0

    def advance(seconds: int) -> None:
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(warmd, "time", SimpleNamespace(monotonic=lambda: elapsed, time=time.time, sleep=advance))
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd, "WAIT_SECONDS", 7200)
    monkeypatch.setenv("WARMD_LANE", lane)
    monkeypatch.chdir(make_repo(tmp_path))

    with pytest.raises(SystemExit) as stopped:
        warmd.main(["run", SCRIPT])
    assert stopped.value.code == 69
    assert elapsed == 90
    assert f"Check its supervisor or install it with install.sh {install_args}." in capsys.readouterr().err
    assert not (state / daemon / "daemon.lock").exists()


def test_the_client_can_probe_a_read_only_daemon_lock(state: Path) -> None:
    home = warmd.Home(state)
    with home.daemon_lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        home.daemon_lock.chmod(0o400)
        assert warmd.daemon_alive(home)
    assert not warmd.daemon_alive(home)


def test_a_start_fault_takes_priority_over_the_daemon_absence_timeout(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = warmd.Home(state / "toy")
    home.root.mkdir()
    elapsed = 0.0

    def after_start_failure(_seconds: float) -> None:
        nonlocal elapsed
        elapsed = 91.0
        home.fault.write_text(f"started {time.time()}\nwarmd daemon: bad thread count\n")

    monkeypatch.setattr(warmd, "time", SimpleNamespace(monotonic=lambda: elapsed, time=time.time, sleep=after_start_failure))
    monkeypatch.setattr(warmd, "WAIT_SECONDS", 100)
    with pytest.raises(SystemExit) as stopped:
        warmd.wait_for_daemon(home, "unused")
    assert stopped.value.code == 79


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
    assert done.returncode == 78 and message in done.stderr and "6 threads" in done.stderr and "a boxrun job" in done.stderr and not requests


def test_the_side_lane_stops_the_side_daemon_and_leaves_the_main_one(state: Path, tmp_path: Path) -> None:
    """Send a side-lane stop to the side daemon alone."""
    repo = make_repo(tmp_path)
    side_requests: list[list[str]] = []
    main_requests: list[list[str]] = []
    with (serve(state, 12, repo_hash(repo), side_requests, daemon="toy-side"),
          serve(state, 16, repo_hash(repo), main_requests)):
        done = client(state, repo, "stop", WARMD_LANE="side")
    assert done.returncode == 0, done.stderr
    assert side_requests == [["STOP"]] and main_requests == []


@pytest.mark.parametrize("command", [["test"], ["stop"]])
def test_a_side_client_refuses_a_daemon_with_a_legacy_repository_name(state: Path, tmp_path: Path, command: list[str]) -> None:
    repo = make_repo(tmp_path)
    daemon = "toy-side"
    legacy = CONFIG.replace('name = "toy"', f'name = "{daemon}"')
    tree = make_repo(state / daemon / "tree", legacy)
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(tree), requests, daemon=daemon):
        done = client(state, repo, *command, WARMD_LANE="side", OMP_NUM_THREADS="6")
    assert done.returncode == 64 and "belongs to 'toy-side'" in done.stderr
    assert (tree / "warmd.toml").read_text() == legacy and requests == []


def test_the_side_lane_requires_a_reservation_of_the_side_daemons_threads(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job that reserves every CPU of the box (the default lane's count) does not run on a 12-thread side daemon."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 12, repo_hash(repo), requests, daemon="toy-side")
    done = client(state, repo, "test", WARMD_LANE="side", OMP_NUM_THREADS="16")
    server.close()
    assert done.returncode == 78 and "reserved 16 CPUs" in done.stderr and "12 threads" in done.stderr and not requests


def test_an_unknown_lane_fails(state: Path, tmp_path: Path) -> None:
    done = client(state, make_repo(tmp_path), "stop", WARMD_LANE="cheap")
    assert done.returncode == 64 and "WARMD_LANE 'cheap'" in done.stderr


def test_a_mac_rejects_side_jobs_before_reading_proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(make_repo(tmp_path))
    monkeypatch.setenv("WARMD_LANE", "side")
    monkeypatch.setattr(warmd, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr, exit=sys.exit))
    monkeypatch.setattr(warmd, "available_memory", lambda: pytest.fail("read /proc on a Mac"))
    with pytest.raises(SystemExit) as stopped:
        warmd.main(["run", SCRIPT])
    assert stopped.value.code == 64 and "Linux boxes only" in capsys.readouterr().err


@pytest.mark.parametrize(("available", "exits"), [(4 << 30, False), ((4 << 30) - 1, True)])
def test_a_side_lane_run_needs_eight_gib_available(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], available: int, exits: bool) -> None:
    monkeypatch.setattr(warmd, "available_memory", lambda: available)
    if not exits:
        warmd.require_side_memory("side")
        return
    with pytest.raises(SystemExit) as stopped:
        warmd.require_side_memory("side")
    assert stopped.value.code == 80 and "4 GiB" in capsys.readouterr().err


def test_the_default_lane_ignores_available_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(warmd, "available_memory", lambda: 0)
    warmd.require_side_memory("main")


@pytest.mark.parametrize("command", [["test"], ["run", SCRIPT]])
def test_side_dispatch_checks_memory_after_waiting_for_the_daemon(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  command: list[str]) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("WARMD_LANE", "side")
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    monkeypatch.setattr(warmd, "STATE", state)
    available = 5 << 30
    monkeypatch.setattr(warmd, "available_memory", lambda: available)
    wait_for_daemon = warmd.wait_for_daemon

    def wait(home: warmd.Home, want_hash: str) -> warmd.Status:
        """Simulate a drop in available memory during the wait."""
        nonlocal available
        found = wait_for_daemon(home, want_hash)
        available = 3 << 30
        return found

    monkeypatch.setattr(warmd, "wait_for_daemon", wait)
    requests: list[list[str]] = []
    with serve(state, 12, repo_hash(repo), requests, daemon="toy-side"), pytest.raises(SystemExit) as stopped:
        warmd.main(command)
    assert stopped.value.code == 80 and requests == []


def test_the_client_runs_the_script_with_its_arguments_and_environment(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    running = subprocess.Popen([str(CLIENT), "run", SCRIPT, "a b", ""], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "2", "OMP_NUM_THREADS": "6", "WARMD_PROBE": 'x"y'})
    stdout, stderr = running.communicate(timeout=60)
    server.close()
    assert running.returncode == 0 and stdout == "hi\n", stderr
    directory, wrapper, _ = requests[0]
    # The run works in the job directory; the daemon reads the script from its tree.
    assert directory == str(repo.resolve()) and wrapper == str(ROOT / "src" / "wrapper.jl")
    fields = run_fields(requests[0])
    assert fields.kind == "run" and fields.client_pid == running.pid and r'WARMD_PROBE=x\"y' in fields.environment
    assert fields.lease == (state / "toy" / "client.lease").read_text()
    assert fields.script_and_args == [SCRIPT, "a b", ""]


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


def test_the_client_stops_a_daemon_with_old_launch_settings(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(repo), requests):
        (repo / "warmd.toml").write_text(CONFIG.replace('project = "test"', 'project = "."'))
        done = client(state, repo, "test", OMP_NUM_THREADS="6")
    assert done.returncode == 73 and "warmd.toml changed" in done.stderr, done.stderr
    assert requests == [["STOP"]]


def test_only_a_setting_that_the_start_reads_changes_the_launch_hash(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    before = repo_hash(repo)
    def changed(text: str) -> bool:
        assert text != CONFIG
        (repo / "warmd.toml").write_text(text)
        return repo_hash(repo) != before

    assert not changed("# a comment\n" + CONFIG)
    assert not changed(CONFIG + 'skip_sources = ["src"]\n')
    assert changed(CONFIG.replace('project = "test"', 'project = "."'))
    assert changed('startup = "1 + 1"\n' + CONFIG)
    assert changed(re.sub(r"\[test\].*", '[test]\nmode = "script"\nentry = "run.jl"\n', CONFIG, flags=re.DOTALL))


def test_the_client_restarts_a_daemon_without_an_image_once_the_trees_packages_match_it(state: Path, tmp_path: Path) -> None:
    """Regression: a daemon that started on another branch's files served later jobs cold, on Julia's default image."""
    repo = make_repo(tmp_path)
    folder = install(state, stamp_for(repo))
    image = hashlib.sha1((folder / "stamp.toml").read_bytes()).hexdigest()
    requests: list[list[str]] = []

    def publish_replacement() -> None:
        deadline = time.monotonic() + 10
        while not requests and time.monotonic() < deadline:
            time.sleep(0.05)
        if requests == [["STOP"]]:
            write_status(state, repo_hash(repo), 6, pid=os.getppid(), image=image)

    with serve(state, 6, repo_hash(repo), requests):
        replacing = threading.Thread(target=publish_replacement, daemon=True)
        replacing.start()
        done = client(state, repo, "test", OMP_NUM_THREADS="6", WARMD_WAIT_SECONDS="10")
        replacing.join(timeout=10)
    assert done.returncode == 0 and done.stdout == "hi\n", done.stderr
    assert "without this tree's system image" in done.stderr
    assert len(requests) == 2 and requests[0] == ["STOP"] and requests[1] != ["STOP"]


@pytest.mark.parametrize(("published", "restarts"), [("none", True), ("rejected:another", True), ("rejected:installed", False), ("older", False)])
def test_the_client_restarts_only_a_daemon_that_could_use_the_trees_image(state: Path, tmp_path: Path, published: str, restarts: bool) -> None:
    """A rebuilt image reaches a daemon whose Julia refused the old one, and no refused image restarts a daemon twice."""
    repo = make_repo(tmp_path)
    folder = install(state, stamp_for(repo))
    published = published.replace("installed", hashlib.sha1((folder / "stamp.toml").read_bytes()).hexdigest())
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(repo), requests):
        write_status(state, repo_hash(repo), 6, image=published)
        done = client(state, repo, "test", OMP_NUM_THREADS="6")
    assert done.returncode == (73 if restarts else 0), done.stderr
    assert (requests == [["STOP"]]) == restarts


def test_a_client_with_the_wrong_cpu_reservation_does_not_request_an_image_restart(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    install(state, stamp_for(repo))
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(repo), requests):
        done = client(state, repo, "test", OMP_NUM_THREADS="2")
    assert done.returncode == 78 and "reserved 2 CPUs" in done.stderr, done.stderr
    assert not requests


def test_the_client_keeps_serving_when_only_the_image_stamp_remains(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    folder = install(state, stamp_for(repo))
    (folder / "sysimage.so").unlink()
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(repo), requests):
        done = client(state, repo, "test", OMP_NUM_THREADS="6")
    assert done.returncode == 0, done.stderr
    assert len(requests) == 1 and requests != [["STOP"]]


def test_the_client_checks_no_image_inputs_for_a_daemon_using_a_custom_image(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_image_check(_home: warmd.Home, _tree: Path) -> warmd.Image:
        """Fail if the client reads image inputs before proceeding."""
        raise AssertionError("a daemon already on a custom image needs no eligibility check")

    monkeypatch.setattr(warmd, "find_image", unexpected_image_check)
    assert not warmd.lacks_image(warmd.Home(state / "toy"), "older-image")


def test_the_client_keeps_a_daemon_using_an_older_custom_image(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    install(state, stamp_for(repo))
    requests: list[list[str]] = []
    with serve(state, 6, repo_hash(repo), requests):
        write_status(state, repo_hash(repo), 6, image="old")
        done = client(state, repo, "test", OMP_NUM_THREADS="6")
    assert done.returncode == 0, done.stderr
    assert len(requests) == 1 and requests != [["STOP"]]


@pytest.mark.parametrize("differs", ["code_hash", "image"])
def test_the_client_uses_a_running_daemon_that_differs(state: Path, tmp_path: Path, differs: str) -> None:
    """Regression: a changed hashed file, installed warmd or system image restarted the daemon cold."""
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    status = state / "toy" / "status"
    status.write_text(re.sub(rf'^{differs} = "\w+"', f'{differs} = "old"', status.read_text(), flags=re.M))
    done = client(state, repo, "test", OMP_NUM_THREADS="6")
    server.close()
    assert done.returncode == 0 and len(requests) == 1 and requests != [["STOP"]], done.stderr


@pytest.mark.parametrize("name", ["Manifest.toml", "Manifest-v1.14.toml"])
def test_the_code_hash_covers_every_manifest(tmp_path: Path, name: str) -> None:
    """Regression: an install that changed only a versioned manifest left running daemons on their old dependencies."""
    before = warmd.code_hash(tmp_path)
    (tmp_path / name).write_text("julia_version = \"1.14.0\"\n")
    assert warmd.code_hash(tmp_path) != before


def test_the_code_hash_covers_extensions(tmp_path: Path) -> None:
    """Distinguish daemon builds that differ only in an extension."""
    extension = tmp_path / "ext" / "WarmDaemonMooncakeExt.jl"
    extension.parent.mkdir()
    extension.write_text("module WarmDaemonMooncakeExt\nend\n")
    before = warmd.code_hash(tmp_path)
    extension.write_text("module WarmDaemonMooncakeExt\n__init__() = nothing\nend\n")
    assert warmd.code_hash(tmp_path) != before




def test_the_client_retries_once_after_a_failed_revision_then_gives_up(state: Path, tmp_path: Path) -> None:
    """A daemon exits after REVISE; the client waits for the next one and gives up after its second REVISE."""
    repo = make_repo(tmp_path)
    requests: list[list[str]] = []
    warned = b"\xe2\x94\x8c Warning: Revise Dep changed from version 1.0.0 to 2.0.0 while loaded.\n"
    replies = (b"\x1eWARMD-REVISE\nfirst\n", warned + b"\x1eWARMD-REVISE\nsecond\n")
    server = serve(state, 6, repo_hash(repo), requests, replies=replies)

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


@pytest.mark.parametrize("separator", [b"\n", b""])
def test_the_client_reports_the_preamble_and_streams_the_acknowledged_run(state: Path, tmp_path: Path, separator: bytes) -> None:
    repo = make_repo(tmp_path)
    preamble = "┌ Warning: a dependency changed while loaded.".encode() + separator
    reply = preamble + warmd.ACK_MARK + b"out\nDaemonMode::end_ok\n"
    with serve(state, 6, repo_hash(repo), [], replies=(reply,)):
        done = client(state, repo, "run", SCRIPT, OMP_NUM_THREADS="6")
    assert (done.returncode, done.stdout) == (0, "out\n"), done.stderr
    assert preamble.decode() in done.stderr


def test_the_client_buffers_preamble_reads(monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    readinto = socket.SocketIO.readinto
    reads = 0

    def counted_readinto(raw: socket.SocketIO, target: bytearray) -> int | None:
        nonlocal reads
        reads += 1
        return readinto(raw, target)

    monkeypatch.setattr(socket.SocketIO, "readinto", counted_readinto)
    preamble = b"Warning: a dependency changed while loaded.\n" * 64
    daemon, client_side = socket.socketpair()
    with daemon, client_side:
        daemon.sendall(preamble + warmd.ACK_MARK + b"out\nDaemonMode::end_ok\n")
        daemon.shutdown(socket.SHUT_WR)
        assert warmd.stream(client_side) == 0
    captured = capfd.readouterr()
    assert (captured.out, captured.err) == ("out\n", preamble.decode())
    assert reads < 16


def test_the_client_honors_a_restart_mark_before_a_reset(monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    readinto = socket.SocketIO.readinto

    def reset_at_end(raw: socket.SocketIO, target: bytearray) -> int | None:
        count = readinto(raw, target)
        if count == 0:
            raise ConnectionResetError
        return count

    monkeypatch.setattr(socket.SocketIO, "readinto", reset_at_end)
    daemon, client_side = socket.socketpair()
    with daemon, client_side:
        daemon.sendall(b"preamble\n" + warmd.REVISE_MARK + b"a dependency changed\n")
        daemon.shutdown(socket.SHUT_WR)
        assert warmd.stream(client_side) == "REVISE"
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "preamble\nwarmd: a dependency changed\n" in captured.err
    assert "connection reset before the restart reply ended" in captured.err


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
    repo, tree = make_repo(tmp_path), make_repo(state / "toy" / "tree")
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
    scripts = [fields.script_and_args[0] for fields in map(run_fields, requests)]
    assert scripts == ["written.jl", str(outside.resolve())]
    # Each run syncs the copied files and its own script, so the earlier run's script leaves the tree.
    assert not (state / "toy" / "tree" / "outside.jl").exists() and not (state / "toy" / "tree" / "written.jl").exists()


def test_a_run_from_a_subdirectory_syncs_the_job_directory_and_keeps_the_subdirectory_as_its_working_directory(state: Path, tmp_path: Path) -> None:
    """Regression: `cd DIR && julia SCRIPT` exited 64 because only the job directory itself held warmd.toml."""
    repo = make_repo(tmp_path / "repo")
    (repo / "sub").mkdir()
    (repo / "sub" / "inner.jl").write_text("println(3)")
    requests: list[list[str]] = []
    server = serve(state, 6, repo_hash(repo), requests)
    done = client(state, repo / "sub", "run", "inner.jl", OMP_NUM_THREADS="6")
    server.close()
    assert done.returncode == 0, done.stderr
    assert requests[0][0] == str((repo / "sub").resolve())
    assert run_fields(requests[0]).script_and_args[0] == "sub/inner.jl"
    assert (state / "toy" / "tree" / "warmd.toml").is_file()


def test_stop_works_from_a_subdirectory(state: Path, tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    (repo / "sub").mkdir()
    assert "no daemon answers" in client(state, repo / "sub", "stop").stderr


@pytest.mark.parametrize(("files", "want"), [("", "x.jl\n"), ("a\n", "a\nx.jl\n"), ("a", "a\nx.jl\n"), ("a\nx.jl\n", "a\nx.jl\n")])
def test_a_script_joins_the_file_list_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: str, want: str) -> None:
    monkeypatch.chdir(tmp_path)
    assert warmd.script_request("x.jl", files, tmp_path.resolve()) == ("x.jl", want)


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
    server.close()
    assert done.returncode == 76 and "stop refused" in done.stderr and not requests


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
    """A warmd checkout, a repository, and stub `jj` and `systemctl` commands for install.sh on localhost."""
    code, repo, bins, home = tmp_path / "code", make_repo(tmp_path / "repo"), tmp_path / "bin", tmp_path / "home"
    for path in ("install.sh", "bin/warmd", "bin/wait_lock.py", "systemd/warmd@.service", "launchd/warmd.plist"):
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
    # A runtime folder without the user manager's socket: install trusts `is-system-running` here.
    (tmp_path / "run").mkdir()
    return code, repo, {**os.environ, "HOME": str(home), "PATH": f"{bins}:{os.environ['PATH']}", "XDG_RUNTIME_DIR": str(tmp_path / "run")}


@pytest.mark.parametrize("threads", ["", "0", "-2"])
def test_install_refuses_a_bad_side_thread_count_before_changing_the_box(tmp_path: Path, threads: str) -> None:
    code, repo, env = install_fixture(tmp_path)
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), threads], env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 64 and "SIDE_THREADS must be a positive integer" in done.stderr
    assert not (Path(env["HOME"]) / ".local").exists()


@pytest.mark.parametrize("threads", [[], ["3"]])
def test_install_refuses_a_repository_using_the_reserved_suffix(tmp_path: Path, threads: list[str]) -> None:
    code, repo, env = install_fixture(tmp_path)
    (repo / "warmd.toml").write_text(CONFIG.replace('name = "toy"', 'name = "toy-side"'))
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), *threads], env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "must not end with '-side'" in done.stderr
    assert not (Path(env["HOME"]) / ".local").exists()


def test_install_refuses_to_replace_a_legacy_daemon_with_a_side_lane(tmp_path: Path) -> None:
    code, repo, env = install_fixture(tmp_path)
    home = Path(env["HOME"])
    legacy = CONFIG.replace('name = "toy"', 'name = "toy-side"')
    tree = make_repo(home / ".local/state/warmd/toy-side/tree", legacy)
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), "3"], env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "belongs to 'toy-side'" in done.stderr
    assert (tree / "warmd.toml").read_text() == legacy
    assert not (home / ".local/share/warmd").exists() and not (tmp_path / "at_restart").exists()


def test_install_on_a_linux_unit_box_starts_the_side_instance_at_its_thread_count(tmp_path: Path) -> None:
    code, repo, env = install_fixture(tmp_path)
    home = Path(env["HOME"])
    systemctl = tmp_path / "bin" / "systemctl"
    original = systemctl.read_text().removeprefix("#!/bin/sh\n")
    systemctl.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$HOME/unit-calls"\n' + original)
    subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), "3"], env=env,
                   check=True, capture_output=True, text=True, timeout=30)
    dropin = home / ".config/systemd/user/warmd@toy-side.service.d/threads.conf"
    assert dropin.read_text() == "[Service]\nEnvironment=WARMD_THREADS=3\n"
    assert (home / "unit-calls").read_text().splitlines() == [
        "--user is-system-running", "--user daemon-reload", "--user stop warmd@toy-side",
        "--user enable warmd@toy-side", "--user restart warmd@toy-side",
    ]
    trees = home / ".local/state/warmd"
    assert (trees / "toy-side/tree/warmd.toml").read_text() == CONFIG and not (trees / "toy").exists()


@pytest.mark.parametrize("remote_contents", [None, "remote = 2\n"])
def test_remote_install_seeds_only_missing_durations(tmp_path: Path, remote_contents: str | None) -> None:
    """Use the remote rsync destination to decide whether it needs a timing seed."""
    code, repo, env = install_fixture(tmp_path)
    local_home, remote_home = Path(env["HOME"]), tmp_path / "remote"
    local_state = local_home / ".local/state/warmd/toy"
    remote_state = remote_home / ".local/state/warmd/toy"
    local_state.mkdir(parents=True)
    remote_state.mkdir(parents=True)
    (local_state / "durations.toml").write_text("local = 1\n")
    if remote_contents is not None:
        (remote_state / "durations.toml").write_text(remote_contents)
    bins = Path(env["PATH"].split(os.pathsep)[0])
    (bins / "ssh").write_text('#!/bin/sh\ncase "$2" in *"test -e "*durations.toml) exit 255;; esac\n'
                              'HOME="$REMOTE_HOME" exec bash -c "$2"\n')
    (bins / "rsync").write_text('#!/usr/bin/env python3\nimport os, sys\n'
                                'args = sys.argv[1:]\n'
                                'args[-1] = os.environ["REMOTE_HOME"] + "/" + args[-1].removeprefix("box:")\n'
                                'os.execv(os.environ["REAL_RSYNC"], [os.environ["REAL_RSYNC"], *args])\n')
    for stub in ("ssh", "rsync"):
        (bins / stub).chmod(0o755)
    rsync = shutil.which("rsync")
    assert rsync is not None
    done = subprocess.run(["bash", str(code / "install.sh"), "box", str(repo)], capture_output=True, text=True,
                          env={**env, "REMOTE_HOME": str(remote_home), "REAL_RSYNC": rsync}, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (remote_state / "durations.toml").read_text() == (remote_contents or "local = 1\n")


def test_install_refuses_a_user_manager_it_cannot_reach(tmp_path: Path) -> None:
    """Regression: a shell without the user bus read "offline" and started a loop outside the unit's memory cap."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    (tmp_path / "run" / "systemd").mkdir()
    with socket.socket(socket.AF_UNIX) as manager:
        manager.bind(str(tmp_path / "run" / "systemd" / "private"))
        done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "cannot reach" in done.stderr
    assert not (Path(env["HOME"]) / ".local").exists(), "install changed the box before it refused"


def test_install_on_a_unit_box_ends_a_loop_of_an_earlier_install(tmp_path: Path) -> None:
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    lock = Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy" / "loop.lock"
    (code / "bin" / "warmd").write_text("#!/bin/sh\nexec sleep 600\n")
    try:
        subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
        # install starts the loop in the background.
        deadline = time.monotonic() + 10
        while len(loops := subprocess.run(["pgrep", "-f", f"^flock -n {lock} "], capture_output=True, text=True).stdout.split()) != 1:
            assert time.monotonic() < deadline, loops
            time.sleep(0.1)
        assert lock.with_name("loop.sh").is_file()
        systemctl = tmp_path / "bin" / "systemctl"
        systemctl.write_text(systemctl.read_text().replace("echo offline", "echo running"))
        subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
        assert not lock.with_name("loop.sh").exists()
        deadline = time.monotonic() + 10
        while running(int(loops[0])):
            assert time.monotonic() < deadline, "the earlier loop outlived the unit install"
            time.sleep(0.1)
    finally:
        for pid in subprocess.run(["pgrep", "-f", str(lock)], capture_output=True, text=True).stdout.split():
            os.killpg(int(pid), signal.SIGKILL)


def test_install_leaves_a_same_named_loop_in_another_home(tmp_path: Path) -> None:
    """A matching loop command can belong to another install home."""
    code, repo, env = install_fixture(tmp_path)
    other_home = tmp_path / "other-home"
    other_client = other_home / ".local/share/warmd/bin/warmd"
    other_client.parent.mkdir(parents=True)
    other_client.write_text("#!/bin/sh\nexec sleep 600\n")
    other_client.chmod(0o755)
    loop = "while :; do WARMD_SUPERVISED=1 ~/.local/share/warmd/bin/warmd daemon toy; sleep 20; done"
    other = subprocess.Popen(["sh", "-c", loop], env={**env, "HOME": str(other_home)}, start_new_session=True)
    try:
        subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
        assert other.poll() is None
    finally:
        with suppress(ProcessLookupError):
            os.killpg(other.pid, signal.SIGKILL)
        other.wait(timeout=5)


def test_install_reports_restart_loop_discovery_errors(tmp_path: Path) -> None:
    code, repo, env = install_fixture(tmp_path)
    process_list = tmp_path / "bin" / "ps"
    process_list.write_text("#!/bin/sh\necho 'cannot list processes' >&2\nexit 2\n")
    process_list.chmod(0o755)
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "cannot list processes" in done.stderr
    assert not (tmp_path / "at_restart").exists()


def test_install_copies_the_code_and_tree_before_it_restarts_the_unit(tmp_path: Path) -> None:
    """Regression: install restarted the unit before the tree held a newly hashed file, so the daemon crash-looped."""
    code, repo, env = install_fixture(tmp_path)
    home = Path(env["HOME"])
    subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
    assert f"{home}/.local/state/warmd/toy/tree/{HASHED[1]}" in (tmp_path / "at_restart").read_text().split()
    unit = (home / ".config" / "systemd" / "user" / "warmd@.service").read_text()
    assert "Environment=WARMD_SUPERVISED=1" in unit and "MemoryHigh" not in unit
    assert (home / ".local" / "share" / "warmd" / "bin" / "wait_lock.py").is_file()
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
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, text=True, timeout=30)
    assert "install: warmd 0123abcd the main commit on localhost\n" in done.stdout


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
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env={**env, **stub}, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and f"install: {refusal.format(code=code)}" in done.stderr
    assert not (Path(env["HOME"]) / ".local").exists() and not (tmp_path / "at_restart").exists()


def test_install_replaces_the_code_whole(tmp_path: Path) -> None:
    """A file deleted from warmd must leave the installed copy, or the code hash would count it."""
    code, repo, env = install_fixture(tmp_path)
    stale = Path(env["HOME"]) / ".local" / "share" / "warmd" / "src" / "deleted.jl"
    stale.parent.mkdir(parents=True)
    stale.write_text("")
    subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
    assert not stale.exists()


def test_install_on_a_mac_writes_a_niced_launchd_agent_and_reloads_it(tmp_path: Path) -> None:
    """Check the plist and launchctl calls for a macOS install."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    (code / "bin" / "warmd").write_text('#!/bin/sh\n[ -z "${WARMD_THREADS+x}${PYTHON_CPU_COUNT+x}" ]\n')
    home, calls = Path(env["HOME"]), tmp_path / "launchctl.log"
    bins = Path(env["PATH"].split(":")[0])
    (bins / "uname").write_text("#!/bin/sh\necho Darwin\n")
    (bins / "launchctl").write_text(f'#!/bin/sh\necho "$*" >> {calls}\n')
    for stub in ("uname", "launchctl"):
        (bins / stub).chmod(0o755)
    (home / ".local" / "bin").mkdir(parents=True)
    (home / ".local" / "bin" / "python3").symlink_to(sys.executable)
    # The side lane is Linux-only. The Mac daemon counts its own CPUs.
    refused = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), "8"], env=env, capture_output=True, text=True, timeout=30)
    assert refused.returncode == 1 and "Linux boxes only" in refused.stderr and not calls.exists()
    # The agent's PATH holds no Python 3.11 yet: install refuses before it copies anything.
    (home / ".local" / "bin" / "python3").unlink()
    (home / ".local" / "bin" / "python3").write_text("#!/bin/sh\nexit 1\n")
    (home / ".local" / "bin" / "python3").chmod(0o755)
    old = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert old.returncode == 1 and "no python3 3.11 or later" in old.stderr and not (home / ".local" / "share" / "warmd").exists()
    (home / ".local" / "bin" / "python3").unlink()
    (home / ".local" / "bin" / "python3").symlink_to(sys.executable)
    lock = home / ".local" / "state" / "warmd" / "toy" / "lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        busy = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert busy.returncode == 1 and "a warmd client holds" in busy.stderr
    subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
    agent = plistlib.loads((home / "Library" / "LaunchAgents" / "dev.warmd.toy.plist").read_bytes())
    shell, option, program = agent["ProgramArguments"]
    assert agent["Label"] == "dev.warmd.toy" and agent["KeepAlive"] is True and agent["ThrottleInterval"] == 20
    assert agent["Nice"] == 20
    assert "WARMD_SUPERVISED=1" in program and "__" not in program
    assert program.endswith('exec "$HOME/.local/share/warmd/bin/warmd" daemon toy')
    subprocess.run([shell, option, program], env={**env, "WARMD_THREADS": "8", "PYTHON_CPU_COUNT": "8"}, check=True, timeout=30)
    assert agent["LowPriorityIO"] is True  # `Interactive` lifts launchd's disk limit too
    assert agent["ProcessType"] == "Interactive"
    uid = str(os.getuid())
    assert calls.read_text().splitlines() == [f"bootout user/{uid}/dev.warmd.toy", f"bootstrap user/{uid} {home}/Library/LaunchAgents/dev.warmd.toy.plist"]
    assert not (home / ".config" / "systemd" / "user" / "warmd@.service").exists()


def test_install_leaves_everything_alone_while_a_client_holds_the_lock(tmp_path: Path) -> None:
    """Regression: install copied a tree under a running job."""
    code, repo, env = install_fixture(tmp_path)
    lock = Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy" / "lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "holds" in done.stderr and "unbound" not in done.stderr
    assert not (tmp_path / "at_restart").exists() and not (Path(env["HOME"]) / ".local" / "share" / "warmd").exists()


def running(pid: int) -> bool:
    """Whether process `pid` exists and is no zombie."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_install_without_systemd_replaces_the_restart_loop(tmp_path: Path) -> None:
    """A box without user systemd runs one shell loop over `warmd daemon NAME`; a second install replaces it."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    starts, lock = tmp_path / "starts", Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy" / "loop.lock"
    log = lock.with_name("loop.log")
    julia = Path(env["HOME"]) / ".juliaup" / "bin" / "julia"
    julia.parent.mkdir(parents=True)
    julia.write_text("#!/bin/sh\nexit 0\n")
    julia.chmod(0o755)
    (code / "bin" / "warmd").write_text(f'#!/bin/sh\n[ "$(command -v julia)" = "{julia}" ] || exit 2\n'
                                       f'echo "$1 $2 $$ $WARMD_SUPERVISED" >> "{starts}"\nexec sleep 600\n')
    try:
        for count in (1, 2):
            subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
            for _ in range(50):
                if starts.is_file() and len(starts.read_text().splitlines()) == count:
                    break
                time.sleep(0.1)
            if count == 1:
                log.write_text("a line from the first loop\n")
        assert log.read_text() == ""
        lines = [line.split() for line in starts.read_text().splitlines()]
        assert [line[:2] + line[3:] for line in lines] == [["daemon", "toy", "1"]] * 2, lines
        assert not running(int(lines[0][2])) and running(int(lines[1][2]))
        # The box runs the loop's script when it boots. A copy beside a live loop exits and leaves the loop's log.
        script = lock.with_name("loop.sh")
        boot_env = {**env, "PATH": "/usr/bin:/bin"}
        log.write_text("a line of the live loop\n")
        assert subprocess.run([str(script)], env=boot_env, start_new_session=True, timeout=30, check=False).returncode == 1
        assert log.read_text() == "a line of the live loop\n" and len(starts.read_text().splitlines()) == 2
        (loop,) = subprocess.run(["pgrep", "-f", f"^flock -n {re.escape(str(lock))} "], capture_output=True, text=True, check=True).stdout.split()
        os.killpg(int(loop), signal.SIGKILL)
        subprocess.run(["flock", "-w", "5", str(lock), "true"], check=True, timeout=10)
        subprocess.run(["sh", "-c", f'"{script}" > /dev/null 2>&1 < /dev/null &'], check=True, env=boot_env)
        for _ in range(50):
            if len(starts.read_text().splitlines()) == 3:
                break
            time.sleep(0.1)
        _, _, last = [line.split() for line in starts.read_text().splitlines()]
        assert last[:2] + last[3:] == ["daemon", "toy", "1"] and running(int(last[2])), last
    finally:
        for pid in subprocess.run(["pgrep", "-f", str(lock)], capture_output=True, text=True).stdout.split():
            os.killpg(int(pid), signal.SIGKILL)


def test_install_keeps_the_log_of_a_loop_that_the_boot_starts_meanwhile(tmp_path: Path) -> None:
    """Regression: install emptied the log of a loop that took the lock between its lock check and its own start."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    state = Path(env["HOME"]) / ".local/state/warmd/toy"
    lock, log = state / "loop.lock", state / "loop.log"
    # The boot's loop starts right after install writes its script.
    stub = Path(env["PATH"].split(":")[0]) / "mv"
    stub.write_text(f'#!/bin/sh\n{shutil.which("mv")} "$@" || exit\ncase "$*" in *loop.sh)\n'
                    f'    setsid flock -n {lock} sh -c "echo a boot diagnostic > {log}; exec sleep 600" > /dev/null 2>&1 < /dev/null &\n'
                    f'    until [ -s {log} ]; do sleep 0.05; done;;\nesac\n')
    stub.chmod(0o755)
    try:
        subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=True, env=env, capture_output=True, timeout=30)
        assert log.read_text() == "a boot diagnostic\n"
    finally:
        for pid in subprocess.run(["pgrep", "-f", str(lock)], capture_output=True, text=True).stdout.split():
            os.killpg(int(pid), signal.SIGKILL)


def test_install_without_systemd_fails_when_it_cannot_open_the_loop_log(tmp_path: Path) -> None:
    """Report log errors before starting a detached loop."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    state = Path(env["HOME"]) / ".local/state/warmd/toy"
    (state / "loop.log").mkdir(parents=True)
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=False, env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode != 0 and str(state / "loop.log") in done.stderr


def test_install_without_systemd_keeps_the_launcher_after_a_partial_write(tmp_path: Path) -> None:
    """A failed update leaves the last complete boot launcher in place."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    script = Path(env["HOME"]) / ".local/state/warmd/toy/loop.sh"
    script.parent.mkdir(parents=True)
    previous = "#!/bin/sh\nexit 0\n"
    script.write_text(previous)
    script.chmod(0o755)
    cat = tmp_path / "bin" / "cat"
    cat.write_text('#!/bin/sh\ncase "$(readlink /proc/$$/fd/1)" in\n'
                   '  */loop.sh*) printf "partial launcher\\n"; exit 29 ;;\n'
                   'esac\nexec /bin/cat "$@"\n')
    cat.chmod(0o755)
    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], check=False, env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 29 and script.read_text() == previous


@pytest.mark.parametrize(("daemon", "thread_counts"), [("toy", ()), ("toy-side", ("3", "4"))])
def test_install_without_systemd_ends_a_loop_that_lost_its_flock(tmp_path: Path, daemon: str, thread_counts: tuple[str, ...]) -> None:
    """Regression: an orphaned restart loop kept the old daemon, and install reported success."""
    code, repo, env = install_fixture(tmp_path, systemd="offline")
    starts, lock = tmp_path / "starts", Path(env["HOME"]) / ".local" / "state" / "warmd" / daemon / "loop.lock"
    (code / "bin" / "warmd").write_text(f'#!/bin/sh\necho "$1 $2 $$ $WARMD_SUPERVISED $WARMD_THREADS" >> {starts}\nexec sleep 600\n')

    def install_and_wait(count: int) -> None:
        threads = [thread_counts[count - 1]] if thread_counts else []
        subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo), *threads], check=True, env=env, capture_output=True, timeout=30)
        for _ in range(50):
            if starts.is_file() and len(starts.read_text().splitlines()) == count:
                return
            time.sleep(0.1)
        pytest.fail(f"expected {count} daemon starts")

    flock_command = f"^flock -n {re.escape(str(lock))} "
    orphan_group: int | None = None
    try:
        install_and_wait(1)
        (flock,) = subprocess.run(["pgrep", "-f", flock_command], capture_output=True, text=True, check=True).stdout.split()
        orphan_group = os.getpgid(int(flock))
        os.kill(int(flock), signal.SIGKILL)
        install_and_wait(2)
        lines = [line.split() for line in starts.read_text().splitlines()]
        first, second = [int(line[2]) for line in lines]
        assert not running(first) and running(second)
        assert all(line[:2] == ["daemon", daemon] for line in lines)
        if thread_counts:
            assert [line[4] for line in lines] == list(thread_counts)
    finally:
        loops = subprocess.run(["pgrep", "-f", flock_command], capture_output=True, text=True)
        assert loops.returncode in (0, 1), loops.stderr
        groups = {int(pid) for pid in loops.stdout.split()}
        if orphan_group is not None:
            groups.add(orphan_group)
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


@pytest.mark.parametrize(("systemd", "held_lock"), [("running", "daemon.lock"), ("offline", "daemon.lock"), ("offline", "loop.lock")])
def test_install_starts_no_daemon_while_an_old_one_holds_its_lock(tmp_path: Path, systemd: str, held_lock: str) -> None:
    """A daemon the installer cannot end keeps serving old code, so install must not report success."""
    code, repo, env = install_fixture(tmp_path, systemd=systemd)
    state = Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy"
    state.mkdir(parents=True)
    with open(state / held_lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "still holds" in done.stderr, done.stderr
    assert not (tmp_path / "at_restart").exists()
    assert not subprocess.run(["pgrep", "-f", str(state / "loop.lock")], capture_output=True, text=True).stdout


@pytest.mark.skipif(sys.platform != "linux", reason="launchd ends a hung daemon on a Mac")
@pytest.mark.parametrize("systemd", ["running", "offline"])
def test_install_kills_a_daemon_that_hangs_in_its_shutdown(tmp_path: Path, systemd: str) -> None:
    """Check recovery when the server kept the flock acquired by its launcher."""
    code, repo, env = install_fixture(tmp_path, systemd=systemd)
    state = Path(env["HOME"]) / ".local" / "state" / "warmd" / "toy"
    state.mkdir(parents=True)
    hang = ("import os, signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "lock = os.fdopen(int(sys.argv[1]), 'a') if sys.argv[1].isdigit() else open(sys.argv[1], 'a')\n"
            "print('ready', flush=True)\ntime.sleep(600)\n")
    (code / "bin" / "warmd").write_text("#!/bin/sh\nexec sleep 600\n")
    command = [sys.executable, "-c", hang]
    lock_path = state / "daemon.lock"
    supervised = {**env, "WARMD_SUPERVISED": "1"}
    with lock_path.open("a") as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX)
        descriptor = launch_lock.fileno()
        hung = subprocess.Popen([*command, str(descriptor)], env=supervised, pass_fds=(descriptor,), stdout=subprocess.PIPE, text=True)
    with hung:
        try:
            with subprocess.Popen([*command, str(lock_path)], env=supervised, stdout=subprocess.PIPE, text=True) as observer:
                try:
                    assert hung.stdout is not None and hung.stdout.readline() == "ready\n"
                    assert observer.stdout is not None and observer.stdout.readline() == "ready\n"
                    done = subprocess.run(["bash", str(code / "install.sh"), "localhost", str(repo)], env=env,
                                          capture_output=True, text=True, timeout=60)
                    assert done.returncode == 0, done.stderr
                    assert hung.wait(timeout=5) == -signal.SIGKILL and f"process {hung.pid} still holds" in done.stderr
                    assert observer.poll() is None, done.stderr
                finally:
                    observer.kill()
        finally:
            hung.kill()
            for pid in subprocess.run(["pgrep", "-f", str(state / "loop.lock")], capture_output=True, text=True).stdout.split():
                with suppress(ProcessLookupError):
                    os.killpg(int(pid), signal.SIGKILL)


@pytest.mark.parametrize(("system", "lock_name"), [("Linux", "loop.lock"), ("Darwin", "daemon.lock")])
def test_install_leaves_lock_recovery_to_the_supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       system: str, lock_name: str) -> None:
    """Only a daemon lock on Linux can trigger forced recovery."""
    def timed_out(lock: object, seconds: int) -> bool:
        return False

    def unexpected_recovery(process: Path, path: Path) -> None:
        pytest.fail(f"attempted to kill process {process} for {path}")

    monkeypatch.setattr(wait_lock, "freed", timed_out)
    monkeypatch.setattr(wait_lock, "kill_holder", unexpected_recovery)
    assert wait_lock.wait_lock(tmp_path / lock_name, system) == 1


@pytest.mark.parametrize("exit_at", [30.0, 59.95])
def test_a_mac_install_waits_for_a_slow_daemon_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_at: float) -> None:
    """Accept a lock released during the last polling interval."""
    lock = tmp_path / "daemon.lock"
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        waited = 0.0

        def pass_time(seconds: float) -> None:
            nonlocal waited
            waited += seconds
            if waited >= exit_at:
                fcntl.flock(held, fcntl.LOCK_UN)

        monkeypatch.setattr(wait_lock, "time", SimpleNamespace(monotonic=lambda: waited, sleep=pass_time))
        assert wait_lock.wait_lock(lock, "Darwin") == 0
        assert exit_at <= waited <= 60.0


def test_a_mac_install_rechecks_the_deadline_after_a_scheduling_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop polling a held lock when a scheduling pause uses up the wait."""
    lock = tmp_path / "daemon.lock"
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        waited = 0.0

        def pass_time(seconds: float) -> None:
            nonlocal waited
            assert waited < 60.0
            waited += max(seconds, 61.0)

        monkeypatch.setattr(wait_lock, "time", SimpleNamespace(monotonic=lambda: waited, sleep=pass_time))
        assert wait_lock.wait_lock(lock, "Darwin") == 1


@pytest.mark.skipif(sys.platform != "linux", reason="recovery runs on Linux only")
def test_install_never_signals_a_process_that_replaced_the_holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """A holder that exits after the inspection gets no signal, and neither does a later process with its id."""
    with subprocess.Popen(["sleep", "600"]) as holder:
        def exits_after_inspection(process: Path, path: Path) -> bool:
            subprocess.run(["kill", "-KILL", str(holder.pid)], check=True)
            holder.wait()
            return True

        monkeypatch.setattr(wait_lock, "holds", exits_after_inspection)
        monkeypatch.setattr(wait_lock.os, "kill", lambda pid, signum: pytest.fail(f"signaled process id {pid}"))
        wait_lock.kill_holder(Path("/proc") / str(holder.pid), tmp_path / "daemon.lock")
    assert capsys.readouterr().err == ""


def test_install_reports_unexpected_errors_reading_a_holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Proc I/O errors must surface during recovery."""
    def unreadable(path: Path) -> bytes:
        raise OSError(f"cannot read {path.name}")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(OSError, match="cannot read environ"):
        wait_lock.holds(tmp_path, tmp_path / "daemon.lock")


# The restart loop that install.sh starts on a box without systemd, with a 1 s pause.
# `cat` ends when the last write end of its stdin closes: at the end of the test process, a SIGKILL included.
GUARDED_LOOP = """exec 3<&0 < /dev/null
{ cat <&3 > /dev/null; kill -KILL 0; } &
exec 3<&-
while :; do %s; sleep 1; done"""


@contextmanager
def restart_loop(state: Path, env: dict[str, str], command: str = f'WARMD_SUPERVISED=1 "{CLIENT}" daemon toy') -> Iterator[int]:
    """Repeat `command` in a process group of its own, with its output in `state`/loop.log; yield the group's id. The group
    ends with the block, or with this process when a cut-off run never leaves the block."""
    with open(state / "loop.log", "w") as log:
        loop = subprocess.Popen(["sh", "-c", GUARDED_LOOP % command], env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.PIPE, start_new_session=True)
    try:
        yield loop.pid
    finally:
        with suppress(ProcessLookupError):
            os.killpg(loop.pid, signal.SIGKILL)
        loop.wait()
        loop.stdin.close()


def test_a_cut_off_test_run_leaves_no_daemon(tmp_path: Path) -> None:
    """Regression: test runs that a time limit killed left eight daemons, which held 6 GB and slowed the box for two hours."""
    script = f"""import os, sys, time
sys.path.insert(0, {str(Path(__file__).parent)!r})
from pathlib import Path
import test_warmd
with test_warmd.restart_loop(Path({str(tmp_path)!r}), dict(os.environ), "sleep 600") as group:
    print(group, flush=True)
    time.sleep(600)
"""
    run = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    group = int(run.stdout.readline())
    os.killpg(group, 0)
    run.kill()
    run.wait()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    os.killpg(group, signal.SIGKILL)
    raise AssertionError("the restart loop outlived its test run")
JULIA_TESTS = pytest.mark.skipif(os.environ.get("WARMD_JULIA_TESTS") != "1", reason="starts Julia daemons; set WARMD_JULIA_TESTS=1 inside a boxrun job")
def julia_version() -> tuple[int, int]:
    """The (major, minor) of the `julia` that a live daemon starts."""
    said = subprocess.run(["julia", "--version"], capture_output=True, text=True, check=True).stdout
    major, minor = re.search(r"(\d+)\.(\d+)", said).groups()
    return int(major), int(minor)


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
    "busy.jl": 'function busy(stop::Real)::Float64\n    total = 0.0\n    while time() < stop\n        total += sin(total)\n    end\n    return total\nend\nbusy(time() + 4)\nprint("1,2")\n',
    "wait.jl": 'run(`sleep 60`; wait = false)\n@async (println("WAITING"); flush(stdout))\nwait(Condition())\n',
    "orphan.jl": ('task = Threads.@spawn (stop = time() + 5; while time() < stop; GC.safepoint(); end)\n'
                  '@async (println("WAITING"); flush(stdout))\nwait(task)\n'),
    # The main task computes when its client leaves, so it takes the interrupt only at its next wait.
    "compute.jl": 'println("WAITING"); flush(stdout)\nstop = time() + 5; while time() < stop; GC.safepoint(); end\nwait(Condition())\n',
    "check.jl": 'println("ENV-CHECK ", get(ENV, "WARMD_LEAK", "absent"), " ", haskey(ENV, "WARMD_TREE"), " ", get(ENV, "WARMD_FIRST", "absent"))\n',
    "peek.jl": ('run(`kill -s $(Sys.isapple() ? "INFO" : "USR1") $(getpid())`)\n'
                'timedwait(() -> Main.WarmDaemon.compile_trace_on() === true, 60) === :ok || error("signal did not enable tracing")\n'
                '@eval peeked(x::Int) = x + 1\nprintln("PEEKED ", Base.invokelatest(peeked, 1))\n'),
    "fresh.jl": '@eval fresh(x::Int) = x + 2\nprintln("FRESH ", Base.invokelatest(fresh, 1))\n',
    # A method keeps its module, so only the clear frees `held`; `kept` is a constant just past the size the daemon names.
    "hold.jl": ('held = zeros(2^20)\ntotal() = sum(held)\nCore.eval(Main, :(HELD = $(WeakRef(held))))\n'
                'const kept = zeros(2^23 + 2^20)\nprintln("HOLD ", total())\n'),
    "held.jl": 'GC.gc(true)\nprintln("HELD ", Main.HELD.value === nothing ? "freed" : "kept")\n',
    "stand_in.jl": ('using Toy\nToy.norm1(::Toy.Point) = -1\n@eval Toy (point::Point)() = point.x\n'
                    'println("STAND-IN ", Toy.norm1(Toy.Point(3)), " ", Toy.Point(3)())\n'),
    "failed_cleanup.jl": 'using Toy\nToy.norm1(::Toy.Point) = -2\nARGS = nothing\n',
    "own_method.jl": 'using Toy\nprintln("OWN ", Toy.norm1(Toy.Point(3)), " ", hasmethod(Toy.Point(3), Tuple{}))\n',
    "shared_file.jl": 'Core.eval(Main, :(BEFORE_RESTART = 1))\ninclude("Toy/src/Toy.jl")\nprintln("SHARED ", Toy.norm1(Toy.Point(-3)))\n',
    "text.jl": ('using Toy\nCore.eval(Main, :(BEFORE_RESTART = 1))\nBase.include_string(Toy, "norm1(::Point) = -1")\n'
                'println("TEXT ", Toy.norm1(Toy.Point(3)))\n'),
    "restarted.jl": 'println("RESTARTED ", !isdefined(Main, :BEFORE_RESTART))\n',
}



@pytest.fixture(scope="module")
def live() -> Iterator[tuple[Path, Path]]:
    """A toy repository and its daemon on 2 threads under the restart loop."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as state_name, tempfile.TemporaryDirectory() as repo_name:
        state, repo = Path(state_name), Path(repo_name)
        for name, text in LIVE_FILES.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        (repo / "warmd.toml").write_text(LIVE_CONFIG)
        (repo / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *LIVE_FILES)))
        env = {**os.environ, "WARMD_STATE": str(state), "WARMD_THREADS": "2"}
        with restart_loop(state, env):
            # The first run loads the tree and prints the load, so each test meets a loaded daemon on any pytest-xdist worker.
            loaded = live_client((state, repo), "run", "args.jl")
            assert loaded.returncode == 0, loaded.stdout + loaded.stderr
            yield state, repo
        print((state / "loop.log").read_text()[-4000:])


def daemon_pid(state: Path) -> int:
    """The pid in the serving daemon's status file."""
    return tomllib.loads((state / "toy" / "status").read_text())["pid"]


def live_client(live: tuple[Path, Path], *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    state, repo = live
    return subprocess.run([str(CLIENT), *args], cwd=repo, capture_output=True, text=True, timeout=1200,
                          env={**{k: v for k, v in os.environ.items() if k not in ("TOY_GPU", "WARMD_TREE")}, "WARMD_STATE": str(state),
                               "WARMD_WAIT_SECONDS": "900", "OMP_NUM_THREADS": "2", **env})


ARGUMENTS = ["a b", "", 'c"d', "e\\f", "it's", '\\"', "line\nbreak", "cr\rx", "tab\tx", "\u00fcn\u00ef", "''", '""', " lead", "trail ", "\\n"]


@contextmanager
def own_daemon(repo: Path, files: dict[str, str], config: str, daemon_env: dict[str, str] | None = None) -> Iterator[Path]:
    """Write `files` and `config` into `repo` and, as install.sh does, into the daemon's tree; run the daemon under its own
    restart loop, with `daemon_env` over this process's environment, and yield its state."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="warmd") as state_name:
        state = Path(state_name)
        for root in (repo, state / "toy" / "tree"):
            for name, text in {**files, "warmd.toml": config}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
        (repo / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *files)))
        env = {**os.environ, **(daemon_env or {}), "WARMD_STATE": str(state), "WARMD_THREADS": "2"}
        with restart_loop(state, env):
            yield state


@JULIA_TESTS
def test_a_live_item_uses_the_current_setup_after_switching_suites(tmp_path: Path) -> None:
    """Rebuild a cached item when switching suites replaced its setup module."""
    repo = tmp_path / "repo"
    files = {name: text for name, text in LIVE_FILES.items() if name.endswith("Project.toml") or name == "Toy/src/Toy.jl"}
    files["Toy/test/a_tests.jl"] = (
        '@testsetup module Fixture\nconst label = :first\nend\n'
        '@testitem "first suite" setup = [Fixture] begin\n'
        '    module Captured\n        const fixture = Main.Fixture\n    end\n'
        '    @test Captured.fixture === Main.Fixture\nend\n'
    )
    files["Toy/alternate/a_tests.jl"] = (
        '@testsetup module Fixture\nconst label = :second\nend\n'
        '@testitem "second suite" setup = [Fixture] begin\n    @test Fixture.label === :second\nend\n'
    )
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        first = live_client((state, repo), "test")
        assert first.returncode == 0 and "first suite" in first.stdout, first.stdout + first.stderr
        pid = daemon_pid(state)
        (repo / "warmd.toml").write_text(LIVE_CONFIG.replace('dir = "test"', 'dir = "alternate"'))
        second = live_client((state, repo), "test")
        assert second.returncode == 0 and "second suite" in second.stdout, second.stdout + second.stderr
        (repo / "warmd.toml").write_text(LIVE_CONFIG)
        again = live_client((state, repo), "test")
        assert again.returncode == 0 and "first suite" in again.stdout, again.stdout + again.stderr
        assert daemon_pid(state) == pid


@JULIA_TESTS
def test_a_profile_signal_during_a_run_leaves_the_next_run_its_output(live: tuple[Path, Path]) -> None:
    """Regression: a profile signal during a sampled run turned on Julia's compile trace for good, on that run's client socket.
    Later runs got EBADF errors in place of their lines, and the daemon aborted once the closed socket's memory was used again."""
    pid = daemon_pid(live[0])
    peek = live_client(live, "run", "peek.jl", WARMD_SAMPLE="yes")
    fresh = live_client(live, "run", "fresh.jl")
    journal = (live[0] / "loop.log").read_text()
    # No client gets a trace line or a write error; the trace of the signaled run's compiles goes to the journal.
    for run in (fresh, peek):
        assert "jl_uv_writecb" not in run.stdout + run.stderr and "precompile(" not in run.stdout + run.stderr, run.stdout + run.stderr
    assert fresh.returncode == 0 and "FRESH 3" in fresh.stdout, fresh.stdout + fresh.stderr
    assert peek.returncode == 0 and "PEEKED 2" in peek.stdout, peek.stdout + peek.stderr
    assert daemon_pid(live[0]) == pid, journal[-4000:]
    assert re.search(r"warmd: compile trace: .*peeked", journal), journal[-4000:]
    assert "turned off a compile trace left on 1 time(s)" in journal, journal[-4000:]


@JULIA_TESTS
def test_the_daemon_frees_a_runs_plain_globals_and_names_its_large_constants(live: tuple[Path, Path]) -> None:
    """Regression: Julia frees no module, so every run's globals stayed in the daemon after the run.
    A timing script's live heap grew about 1 GiB a run, and its collector time grew from 8 to 35 s in 8 runs."""
    hold = live_client(live, "run", "hold.jl")
    held = live_client(live, "run", "held.jl")
    assert hold.returncode == 0 and "HOLD 0.0" in hold.stdout, hold.stdout + hold.stderr
    # The daemon's stdout and stderr share the client's socket, so its lines arrive on the client's stdout.
    assert "warmd: the run leaves constant or typed global `kept` (72 MiB reachable)" in hold.stdout, hold.stdout + hold.stderr
    assert "`held`" not in hold.stdout and "`total`" not in hold.stdout, hold.stdout
    assert held.returncode == 0 and "HELD freed" in held.stdout, held.stdout + held.stderr


@JULIA_TESTS
def test_a_scripts_stand_in_for_a_package_method_ends_with_its_run(live: tuple[Path, Path]) -> None:
    """Regression: a timing script replaced a package's method, and 23 tests of the next job called the stand-in."""
    stand_in = live_client(live, "run", "stand_in.jl")
    own = live_client(live, "run", "own_method.jl")
    assert stand_in.returncode == 0 and "STAND-IN -1 3" in stand_in.stdout, stand_in.stdout + stand_in.stderr
    assert own.returncode == 0 and "OWN 3 false" in own.stdout, own.stdout + own.stderr


@JULIA_TESTS
@pytest.mark.parametrize(("script", "printed"), [("shared_file.jl", "SHARED 3"), ("text.jl", "TEXT -1")])
def test_the_daemon_restarts_when_it_cannot_tell_a_scripts_methods(live: tuple[Path, Path], script: str, printed: str) -> None:
    """A package can include the script's file too, or evaluate text itself, so the next request starts cold."""
    unclear, after = live_client(live, "run", script), live_client(live, "run", "restarted.jl")
    assert unclear.returncode == 0 and printed in unclear.stdout, unclear.stdout + unclear.stderr
    assert after.returncode == 0 and "RESTARTED true" in after.stdout, after.stdout + after.stderr


@JULIA_TESTS
def test_method_cleanup_runs_if_restoring_arguments_fails(live: tuple[Path, Path]) -> None:
    failed = live_client(live, "run", "failed_cleanup.jl")
    own = live_client(live, "run", "own_method.jl")
    assert failed.returncode != 0
    assert "TypeError" in failed.stdout + failed.stderr
    assert own.returncode == 0 and "OWN 3 false" in own.stdout, own.stdout + own.stderr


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
             "Toy/test/runtests.jl": ('using Test, Toy, Extra\n@testset "norm" begin\n'
                                      '    @test Toy.norm1(Toy.Point(-2)) == 2\n    @test Extra.three() == 3\nend\n'
                                      'Toy.norm1(::Toy.Point) = -1\n')}
    config = CONFIG.replace('mode = "testitems"\ndir = "test"\n', 'mode = "script"\nentry = "test/runtests.jl"\n')
    with own_daemon(repo, files, config) as state:
        runs = [live_client((state, repo), "test") for _ in range(2)]
        log = (state / "loop.log").read_text()[-4000:]
    assert [run.returncode for run in runs] == [0, 0], "".join(run.stdout + run.stderr for run in runs) + log
    assert not any("restarting" in run.stderr for run in runs), runs[1].stderr


@JULIA_TESTS
def test_a_live_start_installs_a_source_the_tree_pins_for_a_warmd_dependency(tmp_path: Path) -> None:
    """Regression: warmd's dependencies resolve in the tree's Manifest first. A tree that pinned Revise to a fork the depot
    lacked failed every start before it served."""
    julia = ["julia", "--startup-file=no"]
    found = subprocess.run([*julia, "-e", f'using Pkg; Pkg.activate("{ROOT}"; io = devnull); Pkg.instantiate(); import DaemonMode; print(pkgdir(DaemonMode))'],
                           capture_output=True, text=True, check=True).stdout
    # A git copy of warmd's DaemonMode with one more file: a source tree no depot holds.
    source = tmp_path / "DaemonMode"
    shutil.copytree(found, source, ignore=shutil.ignore_patterns(".git"))
    (source / "warmd_test.txt").write_text("a source tree no depot holds\n")
    git = ["git", "-C", str(source), "-c", "user.name=warmd", "-c", "user.email=warmd@localhost"]
    # The box's own git configuration, such as a hooks path, stays out of the copy's commit.
    alone = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for step in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "copy"]):
        subprocess.run([*git, *step], check=True, env=alone)
    pinned = LIVE_FILES["Toy/test/Project.toml"].replace("\n\n[sources]\n", f'\nDaemonMode = "d749ddd5-2b29-4920-8305-6ff5a704e36e"\n\n[sources]\nDaemonMode = {{url = "{source}", rev = "main"}}\n')
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"}, "Toy/test/Project.toml": pinned}
    # The tree's Manifest records the copy's tree hash; the resolve clones it into a scratch depot, the daemon's lacks it.
    # An empty JULIA_DEPOT_PATH entry leaves out the user depot, which holds the registry, so each path names it.
    user_depot = Path.home() / ".julia"
    staging = tmp_path / "staging"
    for name, text in files.items():
        (staging / name).parent.mkdir(parents=True, exist_ok=True)
        (staging / name).write_text(text)
    subprocess.run([*julia, f"--project={staging / 'Toy/test'}", "-e", "using Pkg; Pkg.resolve()"], check=True,
                   env={**os.environ, "JULIA_DEPOT_PATH": f"{tmp_path / 'resolve-depot'}:{user_depot}:"})
    files["Toy/test/Manifest.toml"] = (staging / "Toy/test/Manifest.toml").read_text()
    repo, depot = tmp_path / "repo", tmp_path / "daemon-depot"
    with own_daemon(repo, files, LIVE_CONFIG, daemon_env={"JULIA_DEPOT_PATH": f"{depot}:{user_depot}:"}) as state:
        done = live_client((state, repo), "run", "args.jl")
        log = (state / "loop.log").read_text()[-4000:]
    assert done.returncode == 0 and "ARGS" in done.stdout, done.stdout + done.stderr + log
    assert any((depot / "packages" / "DaemonMode").iterdir()), "the start did not install the tree's DaemonMode"


RANDOM = 'Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"\n'
# Each broken tree, by the problem its load must name: files over the toy's, and the config lines before LIVE_CONFIG.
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
def test_a_live_first_run_whose_tree_fails_to_load_exits_79_with_the_problem(tmp_path: Path, problem: str) -> None:
    """Regression: a start whose extension failed to load served without it. A failed preload too.
    Then a start that failed its load retried it every 20 s outside any job, using 0.8 cores."""
    repo, (broken, config) = tmp_path / "repo", BROKEN_TREES[problem]
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"}, **broken}
    with own_daemon(repo, files, config + LIVE_CONFIG) as state:
        done = live_client((state, repo), "run", "args.jl")
        log = (state / "loop.log").read_text()[-4000:]
    assert done.returncode == 79 and problem in done.stdout and "the tree failed to load; exiting" in log, done.stdout + done.stderr + log
    assert "ARGS" not in done.stdout, "the script ran on a tree that failed to load"


def served_pid(state: Path, seconds: float = 300) -> int:
    """The pid of the daemon that serves at `state`, once its status file appears."""
    deadline = time.monotonic() + seconds
    while not (state / "toy" / "status").is_file():
        assert time.monotonic() < deadline, (state / "loop.log").read_text()[-4000:]
        time.sleep(0.2)
    return daemon_pid(state)


def children(pid: int) -> list[int]:
    """The child processes of `pid`, from Linux's per-thread lists."""
    return [int(child) for thread in Path(f"/proc/{pid}/task").iterdir() for child in (thread / "children").read_text().split()]


def cpu_seconds(pid: int) -> float:
    """The user and system CPU seconds of process `pid`."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


@JULIA_TESTS
def test_a_live_daemon_idles_unloaded_until_a_run_asks(tmp_path: Path) -> None:
    """Regression: every start precompiled and loaded the tree at once, outside the job of any client."""
    repo = tmp_path / "repo"
    with own_daemon(repo, {name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/")}, LIVE_CONFIG) as state:
        pid = served_pid(state)
        time.sleep(2)  # the server's first accept
        before = cpu_seconds(pid)
        time.sleep(5)
        idle, kids, log = cpu_seconds(pid) - before, children(pid), (state / "loop.log").read_text()
    assert idle < 0.5 and not kids and "warmd ready, unloaded" in log and "warmd loaded" not in log, f"{idle} s, children {kids}\n{log}"


@JULIA_TESTS
def test_a_live_profile_signal_reports_to_the_daemon_log_during_a_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without earlier samples. On macOS, the default leaves the profiler available for a signal."""
    monkeypatch.delenv("WARMD_SAMPLE", raising=False)
    repo = tmp_path / "repo"
    files = {name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/")}
    files["profile-wait.jl"] = 'touch("profile-ready")\nwhile !isfile("profile-finish")\n    sleep(0.05)\nend\n'
    command = [str(CLIENT), "run", "profile-wait.jl"]
    with own_daemon(repo, files, LIVE_CONFIG, {"JULIA_PROFILE_PEEK_HEAP_SNAPSHOT": "false"}) as state:
        environment = {**os.environ, "WARMD_STATE": str(state), "OMP_NUM_THREADS": "2"}
        if sys.platform != "darwin":
            environment["WARMD_SAMPLE"] = "no"
        with (tmp_path / "profile-client.log").open("w+") as output:
            running_client = subprocess.Popen(command, cwd=repo, env=environment, stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 60
                while not (repo / "profile-ready").exists():
                    assert running_client.poll() is None and time.monotonic() < deadline, (state / "loop.log").read_text()[-4000:]
                    time.sleep(0.05)
                profile_signal = signal.SIGINFO if sys.platform == "darwin" else signal.SIGUSR1
                os.kill(daemon_pid(state), profile_signal)
                deadline = time.monotonic() + 60
                while "Total snapshots" not in (log := (state / "loop.log").read_text(errors="replace")):
                    assert running_client.poll() is None and time.monotonic() < deadline, log[-4000:]
                    time.sleep(0.05)
                assert "warmd: profile report on request:" in log and "Thread " in log and " Task " in log
                (repo / "profile-finish").touch()
                code = running_client.wait(timeout=15)
                output.seek(0)
                client_output = output.read()
                assert code == 0, client_output
                assert "Total snapshots" not in client_output and "warmd: profile report on request:" not in client_output
            finally:
                if running_client.poll() is None:
                    (repo / "profile-finish").touch()
                    running_client.kill()
                    running_client.wait(timeout=10)


@JULIA_TESTS
def test_a_live_first_run_loads_the_tree_in_the_daemon_that_took_it(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    files = {name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        pid = served_pid(state)
        done = live_client((state, repo), "run", "args.jl", "x")
        log = (state / "loop.log").read_text()
        after = daemon_pid(state)
    stdout_lines = done.stdout.splitlines()
    assert done.returncode == 0 and "ARGS 78 args.jl" in stdout_lines, done.stdout + done.stderr + log
    assert stdout_lines[-1] == "ARGS 78 args.jl" and "WARMD-USE wall " in done.stderr, done.stdout + done.stderr
    assert after == pid and log.count("warmd loaded") == 1 and "restarting" not in done.stderr, done.stderr + log


def leave_a_running_job(live: tuple[Path, Path], script: str) -> tuple[int, str]:
    """Start `script` through the client, kill the client once the job prints WAITING, and return the daemon's pid and the log
    after the daemon says what it does with the job."""
    state, repo = live
    pid = daemon_pid(state)
    earlier = len((state / "loop.log").read_text())  # the log of this daemon holds the events of every earlier test
    output = state / "cancelling-client.log"
    with output.open("w") as stream:
        leaving = subprocess.Popen([str(CLIENT), "run", script], cwd=repo, stdout=stream, stderr=subprocess.STDOUT,
                                   env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "900", "OMP_NUM_THREADS": "2"})
        try:
            deadline = time.monotonic() + 60
            while "WAITING" not in (reply := output.read_text(errors="replace")):
                assert leaving.poll() is None and time.monotonic() < deadline, reply
                time.sleep(0.05)
        finally:
            if leaving.poll() is None:
                leaving.kill()
            leaving.wait(timeout=10)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        log = (state / "loop.log").read_text()[earlier:]
        if any(outcome in log for outcome in ("the job ended; the daemon stays", "exiting")):
            break
        time.sleep(0.2)
    return pid, (state / "loop.log").read_text()[earlier:][-4000:]


@JULIA_TESTS
@pytest.mark.parametrize("script", ["wait.jl", "orphan.jl", "compute.jl"])
def test_a_client_that_leaves_a_waiting_job_interrupts_it_and_the_daemon_stays(live: tuple[Path, Path], script: str) -> None:
    """`boxrun stop` ends the client; the job ends with an interrupt and the warm daemon serves the next run."""
    pid, log = leave_a_running_job(live, script)
    assert "the client left a running job; interrupting it" in log and "the job ended; the daemon stays" in log, log
    assert running(pid) and daemon_pid(live[0]) == pid, log
    assert re.search(rf"usage of the stopped job \S*{script}:\nWARMD-USE wall ", log), log
    after = live_client(live, "run", "args.jl")
    assert after.returncode == 0 and after.stdout.startswith("ARGS "), after.stdout + after.stderr + log
    assert daemon_pid(live[0]) == pid
    if script == "wait.jl":
        log = (live[0] / "loop.log").read_text()
        assert re.search(r"ended [1-9]\d* process\(es\) the run left running", log) and not children(pid), log


@JULIA_TESTS
def test_a_client_that_leaves_during_revision_does_not_start_its_script(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    files = {**LIVE_FILES, "write_marker.jl": 'write("abandoned-script-ran", "ran")\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "args.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        source = repo / "Toy" / "src" / "Toy.jl"
        source.write_text(source.read_text().replace("module Toy\n", """module Toy
const ABANDONED_REQUEST = let
    child = run(`sleep 60`; wait = false)
    write("revision-child.pid", string(getpid(child)))
    println("WAITING")
    flush(stdout)
    timedwait(() -> Main.WarmDaemon.CLIENT_LEFT[], 30) === :ok || error("the client stayed")
    started = Threads.Atomic{Bool}(false)
    Threads.@spawn :default begin
        deadline = time_ns() + 4_000_000_000
        started[] = true
        while time_ns() < deadline
            GC.safepoint()
        end
        write("revision-task-finished", "done")
    end
    timedwait(() -> started[], 30) === :ok || error("the revision task did not start")
end
""", 1))
        pid, log = leave_a_running_job(live, "write_marker.jl")
        assert "the job ended; the daemon stays" in log, log
        assert not running(int((repo / "revision-child.pid").read_text())), log
        assert (repo / "revision-task-finished").is_file(), log
        after = live_client(live, "run", "args.jl")
        assert after.returncode == 0 and daemon_pid(state) == pid, after.stdout + after.stderr + log
        assert not (repo / "abandoned-script-ran").exists()


@JULIA_TESTS
def test_a_stopped_job_reads_no_file_of_the_next_client(tmp_path: Path) -> None:
    """Keep the tree locked after the client exits and while its job can still read the helper."""
    repo = tmp_path / "repo"
    late = """println("WAITING"); flush(stdout)
deadline = time() + 60
while !isfile("release-stopped-job")
    time() < deadline || error("the test did not release the stopped job")
    GC.safepoint()
end
write("seen", read(joinpath(@__DIR__, "helper.txt")))
wait(Condition())
"""
    with own_daemon(repo, {**LIVE_FILES, "late.jl": late, "helper.txt": "old"}, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "args.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        environment = {**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "900", "OMP_NUM_THREADS": "2"}
        with (tmp_path / "leaving.log").open("w") as stream:
            leaving = subprocess.Popen([str(CLIENT), "run", "late.jl"], cwd=repo, stdout=stream, stderr=subprocess.STDOUT, env=environment)
            try:
                deadline = time.monotonic() + 60
                while "WAITING" not in (reply := (tmp_path / "leaving.log").read_text()):
                    assert leaving.poll() is None and time.monotonic() < deadline, reply
                    time.sleep(0.05)
                leaving.kill()
                leaving.wait(timeout=10)
                home = warmd.Home(state / "toy")
                with home.sync_lock.open("a") as sync:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(sync, fcntl.LOCK_EX | fcntl.LOCK_NB)
                (repo / "helper.txt").write_text("new")
            finally:
                if leaving.poll() is None:
                    leaving.kill()
                    leaving.wait(timeout=10)
                (repo / "release-stopped-job").touch()
        after = live_client(live, "run", "args.jl")
        assert after.returncode == 0, after.stdout + after.stderr
        assert (repo / "seen").read_text() == "old"


@JULIA_TESTS
@pytest.mark.parametrize("loaded", [False, True])
def test_a_request_which_loses_its_lease_before_locking_the_tree_is_skipped(tmp_path: Path, loaded: bool) -> None:
    repo = tmp_path / "repo"
    script = 'write("expired-request-ran", read(joinpath(@__DIR__, "helper.txt")))\n'
    files = {**LIVE_FILES, "expired.jl": script, "helper.txt": "old"}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        pid = served_pid(state)
        if loaded:
            first = live_client(live, "run", "args.jl")
            assert first.returncode == 0, first.stdout + first.stderr
        home = warmd.Home(state / "toy")
        # Retain the socket after dropping the lease. A received EOF must not be necessary.
        with warmd.connect(home, timeout=60) as sock:
            with home.sync_lock.open("a") as tree_lock:
                fcntl.flock(tree_lock, fcntl.LOCK_EX)
                with warmd.client_lease(home) as lease:
                    sock.sendall(warmd.request_bytes(repo, "run", "expired.jl", [], lease))
                    deadline = time.monotonic() + 30
                    while not home.job.is_file():
                        assert time.monotonic() < deadline, (state / "loop.log").read_text()
                        time.sleep(0.05)
                (home.tree / "helper.txt").write_text("new")
            with sock.makefile("rb") as reply:
                assert reply.read() == b"DaemonMode::end_er:130\n"
        assert not (repo / "expired-request-ran").exists()
        assert (state / "loop.log").read_text().count("warmd loaded:") == int(loaded)
        after = live_client(live, "run", "args.jl")
        assert after.returncode == 0 and daemon_pid(state) == pid, after.stdout + after.stderr


@JULIA_TESTS
def test_a_failed_revision_cleans_up_its_subprocess(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    with own_daemon(repo, LIVE_FILES, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "args.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        source = repo / "Toy" / "src" / "Toy.jl"
        source.write_text(source.read_text().replace("module Toy\n", """module Toy
const BROKEN_REVISION = let
    child = run(`sleep 60`; wait = false)
    write("failed-revision-child.pid", string(getpid(child)))
    error("revision failed after spawning a child")
end
""", 1))
        failed = live_client(live, "run", "args.jl")
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert "revision failed after spawning a child" in failed.stdout + failed.stderr
        child_pid = int((repo / "failed-revision-child.pid").read_text())
        deadline = time.monotonic() + 5
        while running(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not running(child_pid)


@JULIA_TESTS
def test_a_cancelled_request_with_failed_cleanup_retires_the_daemon(live: tuple[Path, Path]) -> None:
    state, repo = live
    (repo / "failed_cleanup_after_wait.jl").write_text("ARGS = nothing\n" + LIVE_FILES["wait.jl"])
    pid, log = leave_a_running_job(live, "failed_cleanup_after_wait.jl")
    assert "cleanup after the client left failed; exiting: TypeError" in log, log
    deadline = time.monotonic() + 10
    while running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not running(pid), (state / "loop.log").read_text()[-4000:]


@JULIA_TESTS
def test_a_live_client_that_leaves_during_the_load_ends_it_and_its_precompile(tmp_path: Path) -> None:
    """A job cancelled during the load must leave no precompile to run on outside it."""
    # A new package each run: its precompile never finishes, so no cache of it from an earlier run can skip it.
    identity = uuid.uuid4()
    repo, name = tmp_path / "repo", f"Slow{identity.hex[:12]}"
    slow = f'name = "{name}"\nuuid = "{identity}"\nversion = "0.1.0"\n'
    test_project = (LIVE_FILES["Toy/test/Project.toml"].replace("\n\n[sources]\n", f'\n{name} = "{identity}"\n\n[sources]\n')
                    + f'{name} = {{path = "../../{name}"}}\n')
    files = {**{path: text for path, text in LIVE_FILES.items() if path.startswith("Toy/") or path == "args.jl"},
             "Toy/test/Project.toml": test_project, f"{name}/Project.toml": slow, f"{name}/src/{name}.jl": f"module {name}\nsleep(600)\nend\n"}
    try:
        with own_daemon(repo, files, LIVE_CONFIG) as state:
            pid = served_pid(state)
            leaving = subprocess.Popen([str(CLIENT), "run", "args.jl"], cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       env={**os.environ, "WARMD_STATE": str(state), "WARMD_WAIT_SECONDS": "900", "OMP_NUM_THREADS": "2"})
            deadline = time.monotonic() + 600
            while not (workers := [child for child in children(pid) if f"/{name}/" in Path(f"/proc/{child}/cmdline").read_text()]):
                assert time.monotonic() < deadline and leaving.poll() is None, (state / "loop.log").read_text()[-4000:]
                time.sleep(0.5)
            leaving.kill()
            leaving.wait()
            deadline = time.monotonic() + 30
            while any(map(running, (pid, *workers))) and time.monotonic() < deadline:
                time.sleep(0.2)
            left = [process for process in (pid, *workers) if running(process)]
            log = (state / "loop.log").read_text()[-4000:]
    finally:
        depot = Path(os.environ.get("JULIA_DEPOT_PATH", "").split(":")[0] or Path.home() / ".julia")
        for compiled in depot.glob(f"compiled/*/{name}"):
            shutil.rmtree(compiled)
    assert not left and "the client left during the load; exiting" in log, f"still running: {left}\n{log}"


@JULIA_TESTS
@pytest.mark.parametrize("has_cache_reset", [True, False])
def test_a_live_daemon_loads_its_mooncake_hook_from_the_stacked_environment(tmp_path: Path, has_cache_reset: bool) -> None:
    """Call the cache hook after an edit and name a missing cache reset API."""
    repo = tmp_path / "repo"
    uuid = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
    version = "0.5.27" if has_cache_reset else "0.5.26"
    project = f'[deps]\nMooncake = "{uuid}"\n' + LIVE_FILES["Toy/test/Project.toml"].removeprefix("[deps]\n")
    project += 'Mooncake = {path = "../../Mooncake"}\n'
    reset = "empty_mooncake_caches!() = (clears[] += 1; nothing)\n" if has_cache_reset else ""
    files = {**LIVE_FILES, "Toy/test/Project.toml": project,
             "Mooncake/Project.toml": f'name = "Mooncake"\nuuid = "{uuid}"\nversion = "{version}"\n',
             "Mooncake/src/Mooncake.jl": f"module Mooncake\nconst clears = Ref(0)\n{reset}end\n",
             "moon.jl": 'using Mooncake\nprintln("CACHE CLEARS ", Mooncake.clears[])\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "moon.jl")
        if not has_cache_reset:
            log = (state / "loop.log").read_text()
            assert first.returncode == 1 and "warmd needs Mooncake 0.5.27" in first.stdout + first.stderr + log
            return
        assert first.returncode == 0 and "CACHE CLEARS 0" in first.stdout, first.stdout + first.stderr
        pid = daemon_pid(state)
        source = repo / "Toy" / "src" / "Toy.jl"
        source.write_text(source.read_text().replace("abs(point.x)", "2 * abs(point.x)"))
        edited = live_client(live, "run", "moon.jl")
        assert edited.returncode == 0 and "CACHE CLEARS 1" in edited.stdout, edited.stdout + edited.stderr
        assert daemon_pid(state) == pid


@JULIA_TESTS
@pytest.mark.parametrize("write_map", [False, True])
def test_a_live_run_fails_until_its_failed_extension_loads(tmp_path: Path, write_map: bool) -> None:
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
    config = LIVE_CONFIG
    if write_map:
        files["Toy/test/extension_tests.jl"] = '@testitem "loads trigger" begin\n    using Outside, Trigger\n    println("loaded")\n    @test true\nend\n'
        config += 'skip_sources = ["src"]\n'
    request = ("test", "--write-map", "map") if write_map else ("run", "trigger.jl")
    with own_daemon(repo, files, config) as state:
        first = live_client((state, repo), *request)
        pid = daemon_pid(state)
        second = live_client((state, repo), "run", "args.jl")
        assert daemon_pid(state) == pid, second.stdout + second.stderr
        log = (state / "loop.log").read_text()[-4000:]
    every = first.stdout + first.stderr + second.stdout + second.stderr + log
    problem = "warmd: the run fails: extension OutsideTriggerExt of Outside failed to load"
    assert first.returncode == second.returncode == 1, every
    assert "loaded" in first.stdout and problem in first.stdout + first.stderr, every
    assert "ARGS" not in second.stdout and problem in second.stdout + second.stderr, every
    assert "restart the daemon by hand" in second.stdout + second.stderr, every
    if write_map:
        assert "no map written: a package extension failed to load" in first.stdout, every
        assert not list((repo / "map").rglob("map.toml"))


@JULIA_TESTS
@pytest.mark.parametrize("broken", ["this is not julia", '__init__() = error("broken extension")',
                                    '__precompile__(false)\n__init__() = error("broken extension")'])
def test_a_live_extension_fixed_after_a_failed_load_initializes_once(tmp_path: Path, broken: str) -> None:
    """Regression: warmd ran `__init__` again after Julia's retry had run it, which registered a callback twice."""
    repo, outside = tmp_path / "repo", tmp_path / "Outside"
    trigger = 'Trigger = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\n'
    (outside / "src").mkdir(parents=True)
    (outside / "ext").mkdir()
    (outside / "Project.toml").write_text('name = "Outside"\nuuid = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\nversion = "0.1.0"\n\n[weakdeps]\n'
                                          + trigger + '\n[extensions]\nOutsideTriggerExt = "Trigger"\n')
    (outside / "src" / "Outside.jl").write_text("module Outside\nend\n")
    (outside / "ext" / "OutsideTriggerExt.jl").write_text('module OutsideTriggerExt\nusing Outside, Trigger\n' + broken + '\nend\n')
    test_project = ('[deps]\nOutside = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\n' + trigger + LIVE_FILES["Toy/test/Project.toml"].removeprefix("[deps]\n")
                    + f'Outside = {{path = "{outside}"}}\nTrigger = {{path = "../../Trigger"}}\n')
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/") or name == "args.jl"},
             "Toy/test/Project.toml": test_project, "Trigger/Project.toml": 'name = "Trigger"\nuuid = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\nversion = "0.1.0"\n',
             "Trigger/src/Trigger.jl": "module Trigger\nend\n", "trigger.jl": 'using Outside, Trigger\nprintln("loaded")\n'}
    count = tmp_path / "inits"
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        first = live_client((state, repo), "run", "trigger.jl")
        (outside / "ext" / "OutsideTriggerExt.jl").write_text(
            f'module OutsideTriggerExt\nusing Outside, Trigger\n__init__() = open(io -> println(io), "{count}", "a")\nend\n')
        second = live_client((state, repo), "run", "args.jl")
    every = first.stdout + first.stderr + second.stdout + second.stderr
    assert first.returncode == 1, every
    if julia_version() < (1, 14) and "__init__" in broken:  # Julia 1.13 keeps the extension whose `__init__` threw
        assert second.returncode == 1 and "restart the daemon by hand" in every and not count.exists(), every
    else:
        assert second.returncode == 0, every
        assert count.read_text() == "\n", count.read_text()


@JULIA_TESTS
def test_a_live_extension_of_a_revised_package_loads_against_the_revised_code(tmp_path: Path) -> None:
    """Regression: a daemon applied an edit before the first job loaded the trigger. Julia compiled the extension against the
    package's first cache file, which lacked the new function, and every later job failed."""
    repo, trigger = tmp_path / "repo", 'Trigger = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\n'
    source = "module Toy\nconst SCALE = 1\nnorm1(x) = SCALE * abs(x)\nend\n"
    extension = "module ToyTriggerExt\nusing Toy, Trigger\nToy.extended(::Trigger.Thing) = Toy.norm1(-ANSWER)\nconst ANSWER = 2\nend\n"
    files = {"Toy/Project.toml": LIVE_FILES["Toy/Project.toml"] + "\n[weakdeps]\n" + trigger + '\n[extensions]\nToyTriggerExt = "Trigger"\n',
             "Toy/src/Toy.jl": source, "Toy/ext/ToyTriggerExt.jl": "module ToyTriggerExt\nusing Toy, Trigger\nend\n",
             "Toy/test/Project.toml": LIVE_FILES["Toy/test/Project.toml"].replace("[deps]\n", "[deps]\n" + trigger) + 'Trigger = {path = "../../Trigger"}\n',
             "Trigger/Project.toml": 'name = "Trigger"\nuuid = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\nversion = "0.1.0"\n',
             "Trigger/src/Trigger.jl": "module Trigger\nstruct Thing end\nend\n",
             "args.jl": LIVE_FILES["args.jl"], "trigger.jl": 'using Toy, Trigger\nprintln("EXTENDED ", Base.invokelatest(Toy.extended, Trigger.Thing()))\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        def ran(script: str, code: int = 0) -> str:
            done = live_client((state, repo), "run", script)
            output = done.stdout + done.stderr
            assert done.returncode == code, output + (state / "loop.log").read_text()[-4000:]
            return output

        ran("args.jl")
        pid = daemon_pid(state)
        # The extension needs a function that the package still lacks: the run fails, and the next edit mends it.
        (repo / "Toy/ext/ToyTriggerExt.jl").write_text(extension)
        (repo / "Toy/src/Toy.jl").write_text(source.replace("SCALE = 1", "SCALE = 3"))
        assert "`extended` not defined" in ran("trigger.jl", code=1)
        journal = state / "loop.log"
        extension_error = "Error during loading of extension ToyTriggerExt of Toy"
        previous_errors = journal.read_text().count(extension_error)
        assert "extension ToyTriggerExt of Toy failed to load" in ran("args.jl", code=1)
        assert journal.read_text().count(extension_error) == previous_errors + 1
        (repo / "Toy/src/Toy.jl").write_text(source.replace("SCALE = 1", "SCALE = 3").replace("norm1(x)", "function extended end\nnorm1(x)"))
        assert "EXTENDED 6" in ran("trigger.jl")
        # Revise tracks an extension that came from source.
        (repo / "Toy/ext/ToyTriggerExt.jl").write_text(extension.replace("Toy.norm1(-ANSWER)", "10 * Toy.norm1(-ANSWER)"))
        assert "EXTENDED 60" in ran("trigger.jl")
        assert daemon_pid(state) == pid


@JULIA_TESTS
def test_a_live_first_load_of_a_trigger_after_an_edit_extends_the_new_function(tmp_path: Path) -> None:
    """Load the revised extension after its trigger finishes initialization."""
    repo, trigger = tmp_path / "repo", 'Trigger = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\n'
    nested = 'Nested = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\n'
    files = {"Toy/Project.toml": LIVE_FILES["Toy/Project.toml"] + "\n[weakdeps]\n" + trigger + '\n[extensions]\nToyTriggerExt = "Trigger"\n',
             "Toy/src/Toy.jl": "module Toy\nend\n", "Toy/ext/ToyTriggerExt.jl": "module ToyTriggerExt\nusing Toy, Trigger\nend\n",
             "Toy/test/Project.toml": (LIVE_FILES["Toy/test/Project.toml"].replace("[deps]\n", "[deps]\n" + trigger + nested)
                                       + 'Trigger = {path = "../../Trigger"}\nNested = {path = "../../Nested"}\n'),
             "Trigger/Project.toml": ('name = "Trigger"\nuuid = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\nversion = "0.1.0"\n'
                                      + "\n[deps]\n" + nested),
             "Trigger/src/Trigger.jl": ('__precompile__(false)\nmodule Trigger\nconst READY = Ref(false)\n'
                                        'function __init__()\n    Base.require(@__MODULE__, :Nested)\n    READY[] = true\nend\nend\n'),
             "Nested/Project.toml": 'name = "Nested"\nuuid = "6a2d8f4b-9c1e-4b3a-a5d7-2e4f6a8c0b1d"\nversion = "0.1.0"\n',
             "Nested/src/Nested.jl": "module Nested\nend\n",
             "args.jl": LIVE_FILES["args.jl"], "trigger.jl": 'using Toy, Trigger\nprintln("EXTENDED ", Base.invokelatest(Toy.extended))\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        assert live_client((state, repo), "run", "args.jl").returncode == 0
        pid = daemon_pid(state)
        (repo / "Toy/src/Toy.jl").write_text("module Toy\nfunction extended end\nend\n")
        (repo / "Toy/ext/ToyTriggerExt.jl").write_text(
            "module ToyTriggerExt\nusing Toy, Trigger\n@assert Trigger.READY[]\nToy.extended() = 7\nend\n")
        done = live_client((state, repo), "run", "trigger.jl")
        assert done.returncode == 0 and "EXTENDED 7" in done.stdout and daemon_pid(state) == pid, done.stdout + done.stderr


@JULIA_TESTS
@pytest.mark.parametrize("method", ["Toy.level(::Int) = 1", "@eval Toy level(::Int) = 1"])
def test_a_live_extension_that_fails_halfway_leaves_no_method_behind(tmp_path: Path, method: str) -> None:
    """Regression: a method that an extension gave its parent before it threw stayed after the fix removed it."""
    repo, trigger = tmp_path / "repo", 'Trigger = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\n'
    extension = "module ToyTriggerExt\nusing Toy, Trigger\n{}\nend\n"
    files = {"Toy/Project.toml": LIVE_FILES["Toy/Project.toml"] + "\n[weakdeps]\n" + trigger + '\n[extensions]\nToyTriggerExt = "Trigger"\n',
             "Toy/src/Toy.jl": "module Toy\nend\n", "Toy/ext/ToyTriggerExt.jl": extension.format(""),
             "Toy/test/Project.toml": LIVE_FILES["Toy/test/Project.toml"].replace("[deps]\n", "[deps]\n" + trigger) + 'Trigger = {path = "../../Trigger"}\n',
             "Trigger/Project.toml": 'name = "Trigger"\nuuid = "3c9e7a5d-1b2f-4d6e-8a0c-5e7f9b1d3a2c"\nversion = "0.1.0"\n',
             "Trigger/src/Trigger.jl": "module Trigger\nend\n", "args.jl": LIVE_FILES["args.jl"],
             "trigger.jl": 'using Toy, Trigger\nprintln("LEVEL ", Base.invokelatest(Toy.level, 1))\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        assert live_client((state, repo), "run", "args.jl").returncode == 0
        pid = daemon_pid(state)
        (repo / "Toy/src/Toy.jl").write_text("module Toy\nlevel(x) = 0\nend\n")
        (repo / "Toy/ext/ToyTriggerExt.jl").write_text(extension.format(f'{method}\nerror("halfway")'))
        assert live_client((state, repo), "run", "trigger.jl").returncode == 1
        (repo / "Toy/ext/ToyTriggerExt.jl").write_text(extension.format(""))
        done = live_client((state, repo), "run", "trigger.jl")
        assert done.returncode == 0 and "LEVEL 0" in done.stdout and daemon_pid(state) == pid, done.stdout + done.stderr


@JULIA_TESTS
def test_a_live_run_writes_a_relative_output_into_the_job_directory(live: tuple[Path, Path]) -> None:
    """Regression: the daemon ran scripts in its tree, so a relative output path wrote into home."""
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
def test_a_live_run_reports_the_threads_of_its_work(live: tuple[Path, Path]) -> None:
    """The daemon runs a script on one of its 2 default threads, so a busy script works on 1 thread, in its own file."""
    done = live_client(live, "run", "busy.jl", WARMD_SAMPLE="yes")
    assert done.returncode == 0, done.stdout + done.stderr
    # Regression: the report went into the script's output, after a last line without a newline.
    assert done.stdout == "1,2", done.stdout
    working = re.search(r"WARMD-USE threads \(mean of 2, \d+ samples\): working ([\d.]+)", done.stderr)
    assert working and 0.7 < float(working[1]) < 1.3, done.stderr
    assert re.search(r"WARMD-USE work by file: busy\.jl", done.stderr), done.stderr
    assert re.search(r"WARMD-USE functions \(mean threads inside\): busy \(busy\.jl\) [\d.]+", done.stderr), done.stderr
    assert re.search(r"WARMD-USE serial step: busy \(busy\.jl\) held \d+% of the run with 1\.0 of 2 threads busy", done.stderr), done.stderr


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
def test_a_live_suite_rebuilds_cached_setups_after_a_redefined_type(live: tuple[Path, Path]) -> None:
    """Regression: a cached setup kept the old struct."""
    state, repo = live
    first = live_client(live, "test")
    pid = daemon_pid(state)
    source = repo / "Toy" / "src" / "Toy.jl"
    source.write_text(source.read_text().replace("    x::Int\nend", "    x::Int\n    y::Int\nend\nPoint(x::Int) = Point(x, 0)").replace("abs(point.x)", "abs(point.x) + abs(point.y)"))
    second = live_client(live, "test")
    assert first.returncode == 0 and "WARMD-SKIP 1 of 3 items: skip = " in first.stdout, first.stdout + first.stderr
    assert second.returncode == 0, second.stdout + second.stderr
    assert daemon_pid(state) == pid, second.stderr


@JULIA_TESTS
def test_a_live_gpu_only_suite_runs_once_without_cpu_items_or_a_cpu_floor(tmp_path: Path) -> None:
    project = LIVE_FILES["Toy/test/Project.toml"].replace("[deps]\n", '[deps]\nLinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"\n')
    test_file = "Toy/test/a_tests.jl"
    files = {**LIVE_FILES, "Toy/test/Project.toml": project, test_file: '''
@testitem "excluded CPU item" begin
    @test false
end
@testitem "selected GPU item" begin
    using LinearAlgebra
    @test true
end
'''}
    config = 'gpu_packages = ["LinearAlgebra"]\n' + LIVE_CONFIG.replace("cpu_use_floor = 0.0", "cpu_use_floor = 1.0")
    repo = tmp_path / "repo"
    with own_daemon(repo, files, config) as state:
        for names in ((), (test_file,)):
            done = live_client((state, repo), "test", "--gpu-only", *names)
            assert done.returncode == 0, done.stdout + done.stderr
            assert "selected GPU item" in done.stdout and "excluded CPU item" not in done.stdout
            assert done.stdout.count("WARMD-SUITE wall") == 1
            assert "WARMD-RERUN" not in done.stdout and "WARMD-CPU WARNING" not in done.stdout


@JULIA_TESTS
def test_the_live_gpu_lane_uses_the_clients_reservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HQ_JOB_ID", raising=False)
    monkeypatch.delenv("HQ_RESOURCE_REQUEST_gpus", raising=False)
    project = LIVE_FILES["Toy/test/Project.toml"].replace("[deps]\n", '[deps]\nLinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"\n')
    test_file = "Toy/test/reservation_tests.jl"
    files = {**LIVE_FILES, "Toy/test/Project.toml": project, test_file: '''
@testitem "loads a GPU package" begin
    using LinearAlgebra
    @test true
end
'''}
    config = 'gpu_packages = ["LinearAlgebra"]\n' + LIVE_CONFIG
    repo = tmp_path / "repo"
    with own_daemon(repo, files, config, {"HQ_JOB_ID": "99", "HQ_RESOURCE_REQUEST_gpus": "1"}) as state:
        cpu_client = live_client((state, repo), "test", test_file, HQ_JOB_ID="100")
        assert cpu_client.returncode == 0 and ", 0 on the GPU" in cpu_client.stdout, cpu_client.stdout + cpu_client.stderr
        standalone = live_client((state, repo), "test", test_file)
        assert standalone.returncode == 0 and ", 1 on the GPU" in standalone.stdout, standalone.stdout + standalone.stderr


@JULIA_TESTS
def test_a_live_run_of_only_skipped_items_fails_and_says_why(live: tuple[Path, Path]) -> None:
    """Regression: GPU items run without their variable all skipped, and the run passed with no test."""
    skipped = live_client(live, "test", "Toy/test/gpu_tests.jl")
    on_gpu = live_client(live, "test", "Toy/test/gpu_tests.jl", TOY_GPU="1")
    assert skipped.returncode == 1 and "skip = " in skipped.stdout and "every selected item skipped" in skipped.stdout, skipped.stdout
    assert on_gpu.returncode == 0, on_gpu.stdout + on_gpu.stderr


@JULIA_TESTS
def test_a_live_suite_skips_the_items_that_no_change_reaches(tmp_path: Path) -> None:
    repo, test_file = tmp_path / "repo", "Toy/test/reach_tests.jl"
    source = "module Toy\ntwice(x) = 2x\nthrice(x) = 3x\nbroken(x) = x\nend\n"
    tests = ("@testsetup module Shared\nvalue() = 1\nend\n"
             '@testitem "twice" tags = [:alone] begin\n    haskey(ENV, "TOY_CHANGE_CWD") && cd(mktempdir())\n    @test Toy.twice(2) == 4\nend\n'
             '@testitem "thrice" setup = [Shared] begin\n    @test Toy.thrice(Shared.value()) == 3\nend\n'
             '@testitem "broken" begin\n    @test Toy.broken(1) == 2\nend\n')
    other_test = "Toy/experiments/a_tests.jl"
    files = {name: text for name, text in LIVE_FILES.items() if name.endswith("Project.toml")}
    files |= {"Toy/src/Toy.jl": source, test_file: tests, other_test: '@testitem "outside" begin\n    @test false\nend\n'}
    with own_daemon(repo, files, LIVE_CONFIG + 'skip_sources = ["src"]\n') as state:
        def ran(*args: str, **env: str) -> tuple[set[str], subprocess.CompletedProcess[str]]:
            done = live_client((state, repo), "test", *args, **env)
            return set(re.findall(r"DONE \(\d+/\d+\) \S+ secs (\w+)", done.stdout, re.MULTILINE)), done

        everything = {"twice", "thrice", "broken"}
        names, without_map = ran()
        assert names == everything and "WARMD-SKIPS none: this box has no map" in without_map.stdout, without_map.stdout + without_map.stderr
        names, mapped = ran("--write-map", "out/map", TOY_CHANGE_CWD="1")
        assert names == everything and mapped.returncode == 1 and "wrote the map of 2 passed items" in mapped.stdout, mapped.stdout + mapped.stderr
        installed = state / "toy/skips"
        shutil.copytree(repo / "out/map", installed)
        # A different box has no reference or object from the producer's private Git repository.
        shutil.rmtree(state / "toy/digests.git")
        (state / "toy/digests.index").unlink()

        names, unchanged = ran(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="init.defaultBranch", GIT_CONFIG_VALUE_0="map")
        assert names == {"broken"} and unchanged.returncode == 1 and "2 of 3 items skipped" in unchanged.stdout, unchanged.stdout + unchanged.stderr
        names, extra = ran(other_test)
        assert names == {"outside"} and extra.returncode == 1 and "WARMD-SKIPS" not in extra.stdout, extra.stdout + extra.stderr
        (repo / "Toy/src/Toy.jl").write_text(source.replace("2x", "x + x"))
        names, edited = ran()
        # A failed item has no coverage in the map, so each change of Julia code selects it.
        assert names == {"twice", "broken"} and "keeps 1: runs changed `twice`" in edited.stdout, edited.stdout + edited.stderr
        names, all_items = ran("--all")
        assert names == everything and "WARMD-SKIPS" not in all_items.stdout, all_items.stdout + all_items.stderr
        # The daemon stays through a change of the test options, and the next run follows them.
        daemon = tomllib.loads((state / "toy/status").read_text())["pid"]
        (repo / "warmd.toml").write_text(LIVE_CONFIG)
        names, switched_off = ran()
        assert names == everything and "WARMD-SKIPS" not in switched_off.stdout, switched_off.stdout + switched_off.stderr
        (repo / "warmd.toml").write_text(LIVE_CONFIG + 'skip_sources = ["missing"]\n')
        names, wrong = ran()
        assert not names and wrong.returncode == 1 and "must name a directory inside the tree" in wrong.stdout, wrong.stdout + wrong.stderr
        (repo / "warmd.toml").write_text(LIVE_CONFIG + 'skip_sources = ["src"]\n')
        assert tomllib.loads((state / "toy/status").read_text())["pid"] == daemon
        # The change breaks `thrice` through the setup, and the fixed `broken` passes.
        (repo / "Toy/src/Toy.jl").write_text(source.replace("broken(x) = x", "broken(x) = x + 1"))
        (repo / test_file).write_text(tests.replace("value() = 1", "value() = 2"))
        names, setup_edit = ran(test_file)
        assert names == {"thrice", "broken"} and setup_edit.returncode == 1, setup_edit.stdout + setup_edit.stderr
        # A map run compares its failures with the selection of the box's present map.
        names, second = ran("--write-map", str(installed))
        assert names == everything and "would have skipped 1 of 3 items, 0 of them failed" in second.stdout, second.stdout + second.stderr
        # A package that a branch adds keeps the skips of the items that do not use it.
        extra_uuid = "e57ca0de-0000-4000-8000-000000000001"
        added = {"Extra/Project.toml": f'name = "Extra"\nuuid = "{extra_uuid}"\nversion = "0.1.0"\n', "Extra/src/Extra.jl": "module Extra\nfour() = 4\nend\n",
                 "Toy/test/Project.toml": files["Toy/test/Project.toml"].replace("[deps]\n", f'[deps]\nExtra = "{extra_uuid}"\n') + 'Extra = {path = "../../Extra"}\n',
                 "Toy/test/extra_tests.jl": '@testitem "extra" begin\n    using Extra\n    @test Extra.four() == 4\nend\n'}
        for name, text in added.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        (repo / ".boxrun-files").write_text("".join(f"{name}\n" for name in ("warmd.toml", *{**files, **added})))
        names, extended = ran()
        # The last map holds the edited setup, under which `thrice` failed.
        assert names == {"thrice", "extra"} and "2 of 4 items skipped" in extended.stdout, extended.stdout + extended.stderr
        (replaced,) = installed.glob("*/map.toml")
        replaced.write_text("[incomplete")
        names, rebuilt = ran("--all", "--write-map", str(installed))
        assert names == {*everything, "extra"} and "wrote the map" in rebuilt.stdout, rebuilt.stdout + rebuilt.stderr
        assert tomllib.loads(replaced.read_text())["meta"]["compiled"]
        # The map covers the code of Toy alone, so a change in a package beside it can reach every item.
        (repo / "Extra/src/Extra.jl").write_text("module Extra\nfour() = 2 + 2\nend\n")
        names, beside = ran()
        assert names == {*everything, "extra"} and "packages changed: Extra" in beside.stdout, beside.stdout + beside.stderr


@JULIA_TESTS
def test_a_live_map_after_a_preference_change_comes_from_the_new_constants(tmp_path: Path) -> None:
    """A map that a warm daemon made on a package's old constants would skip, under the new preferences, a test that fails."""
    repo, project = tmp_path / "repo", LIVE_FILES["Toy/Project.toml"] + f'\n[deps]\nDep = "{DEP_UUID}"\n'
    constant = f'const KIND = get(Base.get_preferences(Base.UUID("{DEP_UUID}")), "kind", "default")'
    files = {"Toy/Project.toml": project, "Toy/src/Toy.jl": "module Toy\nend\n", "Toy/test/Project.toml": LIVE_FILES["Toy/test/Project.toml"],
             "Toy/Manifest.toml": f'manifest_format = "2.0"\n\n[[deps.Dep]]\npath = "../Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n',
             "Dep/Project.toml": f'name = "Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n',
             "Dep/src/Dep.jl": f"__precompile__(false)\nmodule Dep\n{constant}\nend\n",
             "Toy/test/kind_tests.jl": '@testitem "default kind" begin\n    using Dep\n    @test Dep.KIND == "default"\nend\n'}
    config = LIVE_CONFIG.replace('project = "test"', 'project = "."').replace('"Toy/Project.toml"', '"Toy/Project.toml", "Toy/Manifest.toml"')
    with own_daemon(repo, files, config + 'skip_sources = ["src"]\n') as state:
        before = live_client((state, repo), "test")
        assert before.returncode == 0, before.stdout + before.stderr
        pid = daemon_pid(state)
        (repo / "Toy/Project.toml").write_text(project + '\n[preferences.Dep]\nkind = "fast"\n')
        mapped = live_client((state, repo), "test", "--write-map", "out/map")
        assert mapped.returncode == 1 and daemon_pid(state) != pid, mapped.stdout + mapped.stderr
        assert "wrote the map of 0 passed items" in mapped.stdout, mapped.stdout + mapped.stderr
        shutil.copytree(repo / "out/map", state / "toy/skips")
        after = live_client((state, repo), "test")
        assert after.returncode == 1 and "secs default kind" in after.stdout, after.stdout + after.stderr


@JULIA_TESTS
def test_a_live_suite_cannot_write_a_map_for_a_tree_it_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tests = '''
@testitem "changes its input" tags = [:alone] begin
    fixture = joinpath(@__DIR__, "input.txt")
    @test read(fixture, String) == "good"
    write(fixture, "bad")
end
'''
    files = {name: text for name, text in LIVE_FILES.items() if name.endswith("Project.toml")}
    files |= {"Toy/src/Toy.jl": "module Toy\nend\n", "Toy/test/edit_tests.jl": tests, "Toy/test/input.txt": "good"}
    with own_daemon(repo, files, LIVE_CONFIG + 'skip_sources = ["src"]\n') as state:
        done = live_client((state, repo), "test", "--write-map", "map")
        assert done.returncode == 1, done.stdout + done.stderr
        assert "the test run changed the listed tree" in done.stdout + done.stderr
        assert not list((repo / "map").rglob("map.toml"))


@JULIA_TESTS
def test_a_live_suite_cannot_certify_items_after_a_world_age_failure(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tests = '''
@testitem "changes the world" begin
    eval(:(defined_late() = 1))
    @test Toy.answer() == 1
end
'''
    files = {name: text for name, text in LIVE_FILES.items() if name.endswith("Project.toml")}
    files |= {"Toy/src/Toy.jl": "module Toy\nanswer() = 1\nend\n", "Toy/test/world_tests.jl": tests}
    with own_daemon(repo, files, LIVE_CONFIG + 'skip_sources = ["src"]\n') as state:
        done = live_client((state, repo), "test", "--write-map", "map")
        assert done.returncode == 1, done.stdout + done.stderr
        assert "WARMD-WORLD FAILED" in done.stdout and "WARMD-SKIPS no map written" in done.stdout
        assert not list((repo / "map").rglob("map.toml"))


@JULIA_TESTS
def test_a_live_suite_runs_after_a_change_to_a_fixture_found_by_readdir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    fixture = "Toy/test/fixtures/input.txt"
    tests = '''
@testitem "discovers fixtures" begin
    files = readdir(joinpath(@__DIR__, "fixtures"); join = true)
    @test all(file -> read(file, String) == "good", files)
end
'''
    files = {name: text for name, text in LIVE_FILES.items() if name.endswith("Project.toml")}
    files |= {"Toy/src/Toy.jl": "module Toy\nend\n", "Toy/test/fixture_tests.jl": tests, fixture: "good"}
    config = LIVE_CONFIG.replace("cpu_use_floor = 0.0", "cpu_use_floor = 0.01") + 'skip_sources = ["src"]\n'
    with own_daemon(repo, files, config) as state:
        mapped = live_client((state, repo), "test", "--write-map", str(state / "toy/skips"))
        assert mapped.returncode == 0, mapped.stdout + mapped.stderr
        unchanged = live_client((state, repo), "test")
        assert unchanged.returncode == 0 and "1 of 1 items skipped" in unchanged.stdout
        (repo / fixture).write_text("bad")
        edited = live_client((state, repo), "test")
        assert edited.returncode == 1, edited.stdout + edited.stderr
        assert f"a fixture in the tests directory changed: {fixture}" in edited.stdout
        assert "WARMD-CPU passed: use at least" in edited.stdout or "WARMD-CPU WARNING" in edited.stdout


DEP_UUID = "0c9d6a1e-8b2f-4f57-9f6e-5a4b3c2d1e0f"


@JULIA_TESTS
def test_a_live_dependency_edit_uses_the_daemons_project(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    files = {**LIVE_FILES, "activate.jl": "using Pkg; Pkg.activate(mktempdir())\n",
             "active.jl": 'println("PROJECT ", basename(dirname(Base.active_project())))\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        first = live_client((state, repo), "run", "activate.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        project = repo / "Toy" / "test" / "Project.toml"
        project.write_text(project.read_text() + "\n# Check the current project after a sync.\n")
        second = live_client((state, repo), "run", "active.jl")
    assert second.returncode == 0 and "PROJECT test" in second.stdout, second.stdout + second.stderr


@JULIA_TESTS
def test_a_live_daemon_resolves_a_removed_manifest_after_a_project_edit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    files = {**LIVE_FILES, "dates.jl": 'using Dates\nprintln("DATE ", Date(2026, 12, 25))\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "args.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        pid = daemon_pid(state)
        project = repo / "Toy" / "test" / "Project.toml"
        project.write_text(project.read_text().replace(
            "[deps]\n", '[deps]\nDates = "ade2ca70-3891-5945-98fb-dc099432e06a"\n',
        ))
        changed = live_client(live, "run", "dates.jl")
        assert changed.returncode == 0 and "DATE 2026-12-25" in changed.stdout, changed.stdout + changed.stderr
        assert daemon_pid(state) != pid and "the active manifest is missing" in changed.stderr, changed.stderr


@JULIA_TESTS
@pytest.mark.parametrize("legacy_manifest", [False, True])
def test_a_live_daemon_restarts_for_a_new_version_of_a_loaded_dependency(tmp_path: Path, legacy_manifest: bool) -> None:
    repo = tmp_path / "repo"
    dependency = {f"Dep{n}/Project.toml": f'name = "Dep"\nuuid = "{DEP_UUID}"\nversion = "{n}.0.0"\n' for n in (1, 2)}
    dependency |= {f"Dep{n}/src/Dep.jl": f"module Dep\nanswer() = {n}\nend\n" for n in (1, 2)}
    manifest = 'manifest_format = "2.0"\n\n[[deps.Dep]]\npath = "../Dep1"\nuuid = "' + DEP_UUID + '"\nversion = "1.0.0"\n'
    files = {**LIVE_FILES, **dependency, "Toy/Project.toml": LIVE_FILES["Toy/Project.toml"] + f'\n[deps]\nDep = "{DEP_UUID}"\n',
             "Toy/Manifest.toml": manifest, "Toy/src/Toy.jl": LIVE_FILES["Toy/src/Toy.jl"].replace("module Toy\n", "module Toy\nusing Dep\n"),
             "dep.jl": 'using Toy\nprintln("DEP ", Toy.Dep.answer())\n'}
    startup = (r'startup = "push!(Main.WarmDaemon.DEVICE_PROBES, '
               r'() -> (print(stderr, \"checking device...\"); flush(stderr); nothing))"' + "\n")
    config = startup + LIVE_CONFIG.replace('project = "test"', 'project = "."').replace('"Toy/Project.toml"', '"Toy/Project.toml", "Toy/Manifest.toml"')
    with own_daemon(repo, files, config) as state:
        first = live_client((state, repo), "run", "dep.jl")
        assert first.returncode == 0 and "DEP 1" in first.stdout, first.stdout + first.stderr
        pid = daemon_pid(state)
        moved_manifest = manifest.replace("Dep1", "Dep2").replace('"1.0.0"', '"2.0.0"')
        if legacy_manifest:
            moved_manifest = moved_manifest.removeprefix('manifest_format = "2.0"\n\n').replace("[[deps.Dep]]", "[[Dep]]")
        (repo / "Toy" / "Manifest.toml").write_text(moved_manifest)
        second = live_client((state, repo), "run", "dep.jl")
        assert second.returncode == 0 and "DEP 2" in second.stdout, second.stdout + second.stderr
        assert daemon_pid(state) != pid and "loaded dependencies changed: Dep" in second.stderr, second.stderr
        assert "checking device..." in second.stderr and "checking device..." not in second.stdout


@JULIA_TESTS
def test_a_live_daemon_stays_when_a_tree_drops_a_loaded_package(tmp_path: Path) -> None:
    """Regression: jobs of a branch with one more package and jobs of the others restarted the daemon in turn."""
    repo = tmp_path / "repo"
    dependency = {f"Dep{n}/Project.toml": f'name = "Dep"\nuuid = "{DEP_UUID}"\nversion = "{n}.0.0"\n' for n in (1, 2)}
    dependency |= {f"Dep{n}/src/Dep.jl": f"module Dep\nanswer() = {n}\nend\n" for n in (1, 2)}
    bare = 'manifest_format = "2.0"\n'
    manifest = bare + '\n[[deps.Dep]]\npath = "../Dep1"\nuuid = "' + DEP_UUID + '"\nversion = "1.0.0"\n'
    project = LIVE_FILES["Toy/Project.toml"]
    with_dep = project + f'\n[deps]\nDep = "{DEP_UUID}"\n'
    files = {**LIVE_FILES, **dependency, "Toy/Project.toml": with_dep, "Toy/Manifest.toml": manifest, "dep.jl": 'using Dep\nprintln("DEP ", Dep.answer())\n'}
    config = LIVE_CONFIG.replace('project = "test"', 'project = "."').replace('"Toy/Project.toml"', '"Toy/Project.toml", "Toy/Manifest.toml"')
    with own_daemon(repo, files, config) as state:
        def run(script: str, project_text: str, manifest_text: str) -> tuple[subprocess.CompletedProcess[str], int]:
            (repo / "Toy" / "Project.toml").write_text(project_text)
            (repo / "Toy" / "Manifest.toml").write_text(manifest_text)
            return live_client((state, repo), "run", script), daemon_pid(state)

        first, pid = run("dep.jl", with_dep, manifest)
        assert first.returncode == 0 and "DEP 1" in first.stdout, first.stdout + first.stderr
        dropped, after_drop = run("args.jl", project, bare)
        assert dropped.returncode == 0 and after_drop == pid, dropped.stdout + dropped.stderr
        missing, after_missing = run("dep.jl", project, bare)
        assert missing.returncode != 0 and after_missing == pid and "Dep not found" in missing.stdout + missing.stderr, missing.stdout + missing.stderr
        back, after_back = run("dep.jl", with_dep, manifest)
        assert back.returncode == 0 and "DEP 1" in back.stdout and after_back == pid, back.stdout + back.stderr
        moved, after_move = run("dep.jl", with_dep, manifest.replace("Dep1", "Dep2").replace('"1.0.0"', '"2.0.0"'))
        assert "DEP 2" in moved.stdout and after_move != pid and "loaded dependencies changed: Dep" in moved.stderr, moved.stdout + moved.stderr


@JULIA_TESTS
def test_a_live_daemon_restarts_when_the_preferences_of_a_loaded_package_change(tmp_path: Path) -> None:
    """Regression: a tree that set another preference ran on the constants of the tree before it."""
    repo = tmp_path / "repo"
    constant = f'const KIND = get(Base.get_preferences(Base.UUID("{DEP_UUID}")), "kind", "default")'
    project = LIVE_FILES["Toy/Project.toml"] + f'\n[deps]\nDep = "{DEP_UUID}"\n'
    files = {**LIVE_FILES, "Toy/Project.toml": project,
             "Toy/Manifest.toml": f'manifest_format = "2.0"\n\n[[deps.Dep]]\npath = "../Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n',
             "Dep/Project.toml": f'name = "Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n',
             "Dep/src/Dep.jl": f"__precompile__(false)\nmodule Dep\n{constant}\nend\n", "dep.jl": 'using Dep\nprintln("KIND ", Dep.KIND)\n'}
    config = LIVE_CONFIG.replace('project = "test"', 'project = "."').replace('"Toy/Project.toml"', '"Toy/Project.toml", "Toy/Manifest.toml"')
    with own_daemon(repo, files, config) as state:
        def kind(preferences: str) -> tuple[str, str, int]:
            (repo / "Toy" / "Project.toml").write_text(project + preferences)
            done = live_client((state, repo), "run", "dep.jl")
            assert done.returncode == 0, done.stdout + done.stderr
            return done.stdout.split("KIND ")[1].split()[0], done.stderr, daemon_pid(state)

        first, _, pid = kind("")
        other, _, after_other = kind('\n[preferences.Absent]\nkind = "x"\n')
        assert (first, other) == ("default", "default") and after_other == pid
        moved, stderr, after_move = kind('\n[preferences.Dep]\nkind = "fast"\n')
        assert moved == "fast" and after_move != pid and "preferences of loaded packages changed: Dep" in stderr, stderr
        same, _, after_same = kind('\n[preferences.Dep]\nkind = "fast"\n')
        assert same == "fast" and after_same == after_move


@JULIA_TESTS
@pytest.mark.parametrize("load_parent_before_drop", [True, False])
def test_a_live_daemon_restarts_when_a_dropped_dependency_can_trigger_an_extension(
    tmp_path: Path, load_parent_before_drop: bool
) -> None:
    repo = tmp_path / "repo"
    parent_uuid = "1c6c6a21-ffa0-484e-82ff-f5dd9bb326a3"
    with_parent = LIVE_FILES["Toy/Project.toml"] + f'\n[deps]\nParentPkg = "{parent_uuid}"\n'
    project_dep = f'Dep = "{DEP_UUID}"\n'
    manifest_parent = f"""manifest_format = "2.0"

[[deps.ParentPkg]]
path = "../ParentPkg"
uuid = "{parent_uuid}"
version = "1.0.0"

    [deps.ParentPkg.weakdeps]
    {project_dep}
    [deps.ParentPkg.extensions]
    ParentDepExt = "Dep"
"""
    manifest_dep = f'\n[[deps.Dep]]\npath = "../Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n'
    files = {**LIVE_FILES, "Toy/Project.toml": with_parent + project_dep,
             "Toy/Manifest.toml": manifest_parent + manifest_dep,
             "Dep/Project.toml": f'name = "Dep"\nuuid = "{DEP_UUID}"\nversion = "1.0.0"\n',
             "Dep/src/Dep.jl": "module Dep\nend\n",
             "ParentPkg/Project.toml": f'name = "ParentPkg"\nuuid = "{parent_uuid}"\nversion = "1.0.0"\n'
                                      f'\n[weakdeps]\n{project_dep}\n[extensions]\nParentDepExt = "Dep"\n',
             "ParentPkg/src/ParentPkg.jl": "module ParentPkg\nanswer(x) = :fallback\nend\n",
             "ParentPkg/ext/ParentDepExt.jl": "module ParentDepExt\nusing ParentPkg, Dep\nParentPkg.answer(::Int) = :extension\nend\n",
             "load_dep.jl": "using Dep\n",
             "load_both.jl": 'using Dep, ParentPkg\nprintln("ANSWER ", ParentPkg.answer(1))\n',
             "answer.jl": 'using ParentPkg\nprintln("ANSWER ", ParentPkg.answer(1))\n'}
    config = LIVE_CONFIG.replace('project = "test"', 'project = "."').replace('"Toy/Project.toml"', '"Toy/Project.toml", "Toy/Manifest.toml"')
    with own_daemon(repo, files, config) as state:
        live = (state, repo)
        first = live_client(live, "run", "load_both.jl" if load_parent_before_drop else "load_dep.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        if load_parent_before_drop:
            assert "ANSWER extension" in first.stdout, first.stdout + first.stderr
        pid = daemon_pid(state)
        (repo / "Toy" / "Project.toml").write_text(with_parent)
        (repo / "Toy" / "Manifest.toml").write_text(manifest_parent)
        dropped = live_client(live, "run", "answer.jl")
        assert dropped.returncode == 0 and "ANSWER fallback" in dropped.stdout, dropped.stdout + dropped.stderr
        assert daemon_pid(state) != pid and "an extension can use a dropped dependency" in dropped.stderr, dropped.stderr


@JULIA_TESTS
def test_a_live_daemon_applies_a_changed_constant_and_function(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    source_name = "Toy/src/Toy.jl"
    source = "module Toy\nconst WIDTH = 32\nconst BLOCKS = WIDTH * 2\nanswer() = 1\nend\n"
    files = {**LIVE_FILES, source_name: source,
             "bindings.jl": 'using Toy\nprintln("BINDINGS ", Toy.WIDTH, " ", Toy.BLOCKS, " ", Toy.answer())\n'}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "bindings.jl")
        assert first.returncode == 0 and "BINDINGS 32 64 1" in first.stdout, first.stdout + first.stderr
        pid = daemon_pid(state)
        (repo / source_name).write_text(source.replace("WIDTH = 32", "WIDTH = 64"))
        revised = live_client(live, "run", "bindings.jl")
        assert revised.returncode == 0 and "BINDINGS 64 128 1" in revised.stdout, revised.stdout + revised.stderr
        assert daemon_pid(state) == pid, revised.stderr
        (repo / source_name).write_text(source.replace("WIDTH = 32", "WIDTH = 64").replace("answer() = 1", "answer() = 2"))
        warm = live_client(live, "run", "bindings.jl")
        assert warm.returncode == 0 and "BINDINGS 64 128 2" in warm.stdout, warm.stdout + warm.stderr
        assert daemon_pid(state) == pid and "restarting the daemon" not in warm.stderr, warm.stderr


@JULIA_TESTS
@pytest.mark.parametrize("bad", ["norm2(point::Point) = (\n", "norm2(point::Point) = (1 = 2)\n"], ids=["parsing", "lowering"])
def test_a_live_daemon_fails_a_run_with_a_syntax_error_and_stays(live: tuple[Path, Path], bad: str) -> None:
    state, repo = live
    source = repo / "Toy" / "src" / "Toy.jl"
    good = source.read_text()
    pid = daemon_pid(state)
    source.write_text(good + bad)
    try:
        broken = live_client(live, "run", "args.jl")
    finally:
        source.write_text(good)  # later tests share the daemon
    assert broken.returncode == 1 and "Syntax errors" in broken.stdout + broken.stderr, broken.stdout + broken.stderr
    fixed = live_client(live, "run", "args.jl")
    assert fixed.returncode == 0 and daemon_pid(state) == pid, fixed.stdout + fixed.stderr


@JULIA_TESTS
def test_a_live_revision_holds_the_sync_lock(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    source_name = "Toy/src/Toy.jl"
    source = "module Toy\nanswer() = 1\nend\n"
    files = {**LIVE_FILES, source_name: source, "answer.jl": "using Toy\nprintln(Toy.answer())\n"}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "answer.jl")
        assert first.returncode == 0 and first.stdout.splitlines()[-1:] == ["1"], first.stdout + first.stderr
        (repo / source_name).write_text("""module Toy
const CHECK_SYNC_LOCK = open(ENV["WARMD_SYNC_LOCK"], "a") do sync_lock
    fd_number = reinterpret(Cint, fd(sync_lock))
    ccall(:flock, Cint, (Cint, Cint), fd_number, Cint(2 | 4)) != 0 || error("sync lock is free during revision")
end
answer() = 2
end
""")
        revised = live_client(live, "run", "answer.jl")
        assert revised.returncode == 0 and revised.stdout.splitlines()[-1:] == ["2"], revised.stdout + revised.stderr


@JULIA_TESTS
def test_a_live_daemon_restarts_after_a_revision_throws_while_evaluating(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    source = repo / "Toy" / "src" / "Toy.jl"
    startup = (r'startup = "push!(WarmDaemon.DEVICE_PROBES, '
               r'() -> println(stderr, \"DEVICE PROBE JOB \", isfile(WarmDaemon.JOB_PATH[])))"' + "\n")
    with own_daemon(repo, LIVE_FILES, startup + LIVE_CONFIG) as state:
        live = (state, repo)
        first = live_client(live, "run", "args.jl")
        assert first.returncode == 0, first.stdout + first.stderr
        good = source.read_text()
        pid = daemon_pid(state)
        source.write_text(good.replace("module Toy\n", "module Toy\nusing NotADependencyOfToy\n", 1))
        broken = live_client(live, "run", "args.jl")
        assert broken.returncode == 1 and "Revise failed" in broken.stdout + broken.stderr, broken.stdout + broken.stderr
        assert "DEVICE PROBE JOB true" in broken.stderr
        assert daemon_pid(state) == pid
        source.write_text(good)
        fixed = live_client(live, "run", "args.jl")
        assert fixed.returncode == 0 and daemon_pid(state) != pid, fixed.stdout + fixed.stderr
        assert "restarting the daemon" in fixed.stderr
        assert "DEVICE PROBE" not in fixed.stderr


LOCK_DESCRIPTOR_PROBE = """import errno
import os
import sys

lock = os.stat(sys.argv[1])
for entry in os.listdir("/dev/fd"):
    if not entry.isdecimal():
        continue
    try:
        opened = os.fstat(int(entry))
    except OSError as problem:
        if problem.errno != errno.EBADF:
            raise
        continue
    if os.path.samestat(opened, lock):
        sys.exit(f"the subprocess inherited a lock on {sys.argv[1]}")
"""


@JULIA_TESTS
def test_a_live_script_subprocess_does_not_inherit_the_daemon_lock(
    live: tuple[Path, Path], tmp_path: Path
) -> None:
    """Check that a subprocess of a warmd job cannot retain the daemon lock."""
    state, repo = live
    probe = tmp_path / "probe.py"
    probe.write_text(LOCK_DESCRIPTOR_PROBE)
    script = repo / "lock_probe.jl"
    script.write_text("run(Cmd(ARGS))\n")
    try:
        done = live_client(live, "run", script.name, sys.executable, str(probe), str(state / "toy" / "daemon.lock"))
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        script.unlink()


@JULIA_TESTS
def test_a_live_script_subprocess_does_not_inherit_the_image_lock(tmp_path: Path) -> None:
    query = 'println(VERSION, "+", Base.GIT_VERSION_INFO.commit_short); println(unsafe_string(Base.JLOptions().image_file))'
    julia = subprocess.run(["julia", "--startup-file=no", "-e", query], capture_output=True, check=True, text=True, timeout=30)
    build, default_image = julia.stdout.splitlines()
    probe = tmp_path / "probe.py"
    probe.write_text(LOCK_DESCRIPTOR_PROBE)
    repo = tmp_path / "repo"
    files = {name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/")}
    files["Toy/Manifest.toml"] = 'manifest_format = "2.0"\n'
    files["lock_probe.jl"] = "run(Cmd(ARGS))\n"
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        home = warmd.Home(state / "toy")
        folder = home.root / "image-first"
        folder.mkdir()
        (folder / "sysimage.so").symlink_to(default_image)
        stamp = f'julia = "{build}"\nmanifest = "Toy/Manifest.toml"\n[sources]\n'
        (folder / "stamp.toml").write_text(stamp)
        home.image.symlink_to(folder.name)

        done = live_client((state, repo), "run", "lock_probe.jl", sys.executable, str(probe), str(folder), WARMD_SAMPLE="no")
        assert done.returncode == 0, done.stdout + done.stderr
        status = tomllib.loads(home.status.read_text())
        assert status["image"] == hashlib.sha1(stamp.encode()).hexdigest()


@JULIA_TESTS
def test_a_live_stop_ends_the_daemon_and_the_loop_starts_another(live: tuple[Path, Path]) -> None:
    state, repo = live
    pid = daemon_pid(state)
    assert client(state, repo, "stop").returncode == 0
    assert live_client(live, "run", "args.jl").returncode == 0
    assert daemon_pid(state) != pid


def test_a_mac_start_fault_names_the_julia_channel_that_exited(state: Path, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    make_repo(state / "toy" / "tree", 'julia = "fork"\n' + CONFIG)
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd.sys, "platform", "darwin")
    monkeypatch.setattr(warmd, "memory_budget", lambda: 16 * 2**30)
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.setenv("WARMD_THREADS", "2")
    monkeypatch.setenv("PATH", fake_julia(tmp_path, "exit 1"))

    since = time.time()
    with pytest.raises(SystemExit) as stopped:
        warmd.daemon("toy")
    assert stopped.value.code == 2
    assert "julia +fork exited with code 1" in warmd.start_fault(warmd.Home(state / "toy"), since)


def test_a_mac_daemon_reports_an_unknown_cpu_count_to_waiting_clients(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_repo(state / "toy" / "tree")
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd.sys, "platform", "darwin")
    monkeypatch.delattr(warmd.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(warmd.os, "cpu_count", lambda: None)
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.delenv("WARMD_THREADS", raising=False)

    since = time.time()
    with pytest.raises(SystemExit) as stopped:
        warmd.daemon("toy")
    assert stopped.value.code == 2
    assert "cannot count the CPUs" in warmd.start_fault(warmd.Home(state / "toy"), since)


def test_the_darwin_branches_of_the_memory_and_cpu_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(warmd.sys, "platform", "darwin")
    monkeypatch.setattr(warmd.subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], 0, "17179869184\n"))
    assert warmd.total_memory() == warmd.memory_budget() == 17179869184
    monkeypatch.delattr(warmd.os, "sched_getaffinity")
    assert warmd.usable_cpus() == os.cpu_count()


@pytest.mark.skipif(sys.platform == "darwin", reason="cgroups are a Linux feature")
def test_a_passing_squeeze_leaves_the_heap_size_of_a_new_daemon_alone(state: Path, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """A watchdog lowers memory.high for seconds. A hard limit on the unit or on a parent still counts."""
    ram, unit, membership = 32 * 2**30, tmp_path / "jobs.slice" / "daemon.service", tmp_path / "membership"
    unit.mkdir(parents=True)
    membership.write_text("0::/jobs.slice/daemon.service\n")
    monkeypatch.setattr(warmd, "total_memory", lambda: ram)
    (unit / "memory.high").write_text(f"{400 * 2**20}\n")
    (unit / "memory.max").write_text("max\n")
    assert warmd.memory_budget(membership, tmp_path) == ram
    (unit.parent / "memory.max").write_text(f"{ram // 2}\n")
    assert warmd.memory_budget(membership, tmp_path) == ram // 2
    (unit / "memory.max").write_text(f"{ram // 4}\n")
    assert warmd.memory_budget(membership, tmp_path) == ram // 4
    (tmp_path / "memory.max").write_text(f"{ram // 8}\n")
    assert warmd.memory_budget(membership, tmp_path) == ram // 8
    membership.write_text("0::/\n")
    assert warmd.memory_budget(membership, tmp_path) == ram // 8

    membership.write_text("0::/jobs.slice/daemon.service\n")
    (tmp_path / "memory.max").unlink()
    launch = tmp_path / "launch"
    path = fake_julia(tmp_path, '[[ $ARGV == *serve* ]] || exit 0\n'
                      f'printf "%s\\n%s\\n" "$WARMD_MEMORY_BUDGET" "$ARGV" > {shlex.quote(str(launch))}\n'
                      'touch "$WARMD_STATUS"\n')
    make_repo(state / "toy" / "tree")
    read_budget = warmd.memory_budget
    monkeypatch.setattr(warmd, "memory_budget", lambda: read_budget(membership, tmp_path))
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.setenv("WARMD_THREADS", "2")
    assert warmd.daemon("toy") == 0
    budget, arguments = launch.read_text().splitlines()
    assert int(budget) == ram // 4
    assert "--heap-size-hint=6144M" in arguments.split()


@pytest.mark.parametrize("invalid_limit", ["malformed", "directory"])
def test_a_daemon_reports_an_unreadable_hard_memory_limit(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        invalid_limit: str) -> None:
    home = warmd.Home(state / "toy")
    make_repo(home.tree)
    membership = tmp_path / "membership"
    membership.write_text("0::/daemon.service\n")
    limit = tmp_path / "daemon.service" / "memory.max"
    limit.parent.mkdir()
    if invalid_limit == "malformed":
        limit.write_text("bad\n")
    else:
        limit.mkdir()
    read_budget = warmd.memory_budget
    monkeypatch.setattr(warmd, "STATE", state)
    monkeypatch.setattr(warmd.sys, "platform", "linux")
    monkeypatch.setattr(warmd, "total_memory", lambda: 32 * 2**30)
    monkeypatch.setattr(warmd, "memory_budget", lambda: read_budget(membership, tmp_path))
    monkeypatch.setattr(warmd.subprocess, "run", lambda *_a, **_k: pytest.fail("started Julia with a broken memory limit"))
    monkeypatch.setenv("WARMD_SUPERVISED", "1")
    monkeypatch.setenv("WARMD_THREADS", "2")
    since = time.time()
    with pytest.raises(SystemExit) as stopped:
        warmd.daemon("toy")
    fault = warmd.start_fault(home, since)
    assert stopped.value.code == 2 and "cannot determine the daemon heap hint" in fault and str(limit) in fault


def stalled_reply(sock: socket.socket, lines: list[bytes], gap: float, end: bool) -> None:
    """A daemon side that sends the ACK, then `lines` `gap` seconds apart; then, if `end`, the end token and a close, as
    DaemonMode ends a reply. Without `end` the connection stays open, as a hung run leaves it."""
    sock.sendall(warmd.ACK_MARK)
    for each in lines:
        time.sleep(gap)
        sock.sendall(each)
    if end:
        sock.sendall(b"DaemonMode::end_ok\n")
        sock.close()


@pytest.mark.parametrize("split", [False, True])
def test_a_run_silent_past_its_stall_bound_stalls(capfd: pytest.CaptureFixture[str], split: bool) -> None:
    """Regression: a Julia inference deadlock hung suites for hours with the client waiting."""
    daemon, client_side = socket.socketpair()
    bound = [b"WARMD-STALL-B", b"OUND 1\n"] if split else [b"WARMD-STALL-BOUND 1\n"]
    threading.Thread(target=stalled_reply, args=(daemon, [b"before\n", *bound], 0.0, False), daemon=True).start()
    started = time.monotonic()
    assert warmd.stream(client_side) == "STALL"
    assert 1 <= time.monotonic() - started < 5
    assert "WARMD-STALL FAILED: no output for 1 s" in capfd.readouterr().out
    daemon.close()


def test_output_within_the_stall_bound_keeps_the_run_going() -> None:
    daemon, client_side = socket.socketpair()
    lines = [b"WARMD-STALL-BOUND 1\n", *[b"DONE item\n"] * 4]
    threading.Thread(target=stalled_reply, args=(daemon, lines, 0.6, True), daemon=True).start()
    assert warmd.stream(client_side) == 0


def test_a_run_without_a_stall_bound_waits() -> None:
    daemon, client_side = socket.socketpair()
    threading.Thread(target=stalled_reply, args=(daemon, [b"out\n"], 1.5, True), daemon=True).start()
    assert warmd.stream(client_side) == 0


@JULIA_TESTS
def test_a_live_daemon_restarts_before_the_next_request_when_it_exceeds_its_live_memory_budget(tmp_path: Path) -> None:
    """Use a small collector budget so a small retained buffer exercises the cold retry."""
    repo = tmp_path / "repo"
    script = ('using WarmDaemon\n'
              'const BUFFER = fill(UInt8(1), 16 * 2^20)\n'
              'Core.eval(Main, :(const WARMD_RESTART_BUFFER = $BUFFER))\n'
              'WarmDaemon.Governor.set_collection_limit!(4 * sizeof(BUFFER))\n'
              'WarmDaemon.Governor.FIRST_KEPT[] = 1\n'
              'println("RETAINED ", sizeof(BUFFER))\n')
    files = {**LIVE_FILES, "retain.jl": script}
    with own_daemon(repo, files, LIVE_CONFIG) as state:
        first = live_client((state, repo), "run", "retain.jl")
        assert first.returncode == 0 and "RETAINED" in first.stdout, first.stdout + first.stderr
        previous = daemon_pid(state)
        second = live_client((state, repo), "run", "args.jl")
        assert second.returncode == 0 and second.stdout.count("ARGS ") == 1, second.stdout + second.stderr
        assert "earlier runs left" in second.stderr and "memory budget" in second.stderr, second.stderr
        assert daemon_pid(state) != previous


@JULIA_TESTS
def test_a_live_daemon_governs_its_collector_within_the_trees_limits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    script = ('observed = timedwait(() -> Base.JLOptions().heap_target_increment == 3, 10)\n'
              'println("GOVERNOR ", observed)\n')
    files = {**{name: text for name, text in LIVE_FILES.items() if name.startswith("Toy/")}, "governor.jl": script}
    config = ('startup = "WarmDaemon.Governor.LIMITS[] = WarmDaemon.Governor.Limits(; reserve = 0, smallest = 0, '
              'largest = 3, guard_share = 0)"\n'
              + LIVE_CONFIG)
    item = ('@testitem "a suite is governed too" begin\n'
            '    @test timedwait(() -> Base.JLOptions().heap_target_increment == 3, 30) === :ok\n'
            'end\n')
    files["Toy/test/step_tests.jl"] = item
    with own_daemon(repo, files, config) as state:
        other_status = tmp_path / "status"
        done = live_client((state, repo), "run", "governor.jl", WARMD_STATUS=str(other_status))
        governor_log = state / "toy" / "governor.log"
        assert governor_log.is_file()
        readings = [line for line in governor_log.read_text().splitlines() if " first step=" in line]
        assert readings and all(" live=" in line and " room=" not in line for line in readings)
        assert not other_status.with_name("governor.log").exists()
        governor_log.unlink()
        governor_log.mkdir()
        suite = live_client((state, repo), "test", "Toy/test/step_tests.jl")
        log = (state / "loop.log").read_text()[-4000:]
    assert done.returncode == 0 and "GOVERNOR ok" in done.stdout, done.stdout + done.stderr + log
    assert suite.returncode == 0, suite.stdout + suite.stderr + log
    assert "expected a regular log file" in suite.stdout + suite.stderr
