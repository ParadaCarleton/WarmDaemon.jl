"""Wait for an installer lock to become free."""

import ctypes
import fcntl
import os
import signal
import sys
import time
from pathlib import Path
from typing import IO


# Seconds that an old daemon gets to exit. launchd sends SIGKILL 20 s after its SIGTERM, and freeing a large heap takes seconds more.
EXIT_SECONDS = {"Linux": 10, "Darwin": 60}


def freed(lock: IO[str], seconds: int) -> bool:
    """Try to acquire the lock for `seconds`."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.1, remaining))


def holds(process: Path, path: Path) -> bool:
    """Check whether a supervised process holds the exclusive flock through a descriptor of the lock file.

    Match by path: on btrfs the device in `fdinfo` differs from the one in `stat`.
    """
    try:
        if b"WARMD_SUPERVISED=1" not in (process / "environ").read_bytes().split(b"\0"):
            return False
        for file in (process / "fd").iterdir():
            try:
                if file.resolve() == path and "FLOCK  ADVISORY  WRITE" in (process / "fdinfo" / file.name).read_text(encoding="ascii"):
                    return True
            except (FileNotFoundError, ProcessLookupError):
                continue
        return False
    except (FileNotFoundError, ProcessLookupError):
        return False


def kill_opened(descriptor: int) -> None:
    """Send SIGKILL to the process whose proc directory is open. Call libc, since some Python builds lack `signal.pidfd_send_signal`."""
    send = ctypes.CDLL(None, use_errno=True).pidfd_send_signal
    send.argtypes, send.restype = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint), ctypes.c_int
    if send(descriptor, signal.SIGKILL, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "pidfd_send_signal failed")


def kill_holder(process: Path, path: Path) -> None:
    """Kill the process if it holds the lock. Inspect and signal it through one descriptor, so a reused process id is safe."""
    try:
        if process.stat().st_uid != os.geteuid():
            return
        descriptor = os.open(process, os.O_RDONLY | os.O_DIRECTORY)
    except (FileNotFoundError, ProcessLookupError):
        return
    try:
        if holds(Path("/proc/self/fd") / str(descriptor), path):
            kill_opened(descriptor)
            print(f"install: process {process.name} still holds {path}; sent SIGKILL", file=sys.stderr)
    except ProcessLookupError:
        return
    except PermissionError as problem:
        print(f"install: cannot inspect process {process.name}: {problem}", file=sys.stderr)
    finally:
        os.close(descriptor)


def wait_lock(path: Path, system: str) -> int:
    """Wait for the lock. Recover a daemon lock held after a Linux shutdown."""
    recover = system == "Linux" and path.name == "daemon.lock"
    path = path.expanduser().resolve()
    with path.open("a") as lock:
        if freed(lock, EXIT_SECONDS[system]):
            return 0
        if not recover:
            return 1
        for process in Path("/proc").iterdir():
            if process.name.isdecimal():
                kill_holder(process, path)
        return int(not freed(lock, EXIT_SECONDS[system]))


if __name__ == "__main__":
    sys.exit(wait_lock(Path(sys.argv[1]), sys.argv[2]))
