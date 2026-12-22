"""Wait for an installer lock to become free."""

import fcntl
import os
import signal
import sys
import time
from pathlib import Path
from typing import IO


def freed(lock: IO[str]) -> bool:
    """Try to acquire the lock for ten seconds."""
    for _ in range(100):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            time.sleep(0.1)
    return False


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


def kill_holder(process: Path, path: Path) -> None:
    """Kill the process if it holds the lock. Some Python builds lack `signal.pidfd_send_signal`, so signal by process id."""
    try:
        if process.stat().st_uid != os.geteuid() or not holds(process, path):
            return
        os.kill(int(process.name), signal.SIGKILL)
        print(f"install: process {process.name} still holds {path}; sent SIGKILL", file=sys.stderr)
    except (FileNotFoundError, ProcessLookupError):
        return
    except PermissionError as problem:
        print(f"install: cannot inspect process {process.name}: {problem}", file=sys.stderr)


def wait_lock(path: Path, system: str) -> int:
    """Wait for the lock. Recover a daemon lock held after a Linux shutdown."""
    recover = system == "Linux" and path.name == "daemon.lock"
    path = path.expanduser().resolve()
    with path.open("a") as lock:
        if freed(lock):
            return 0
        if not recover:
            return 1
        for process in Path("/proc").iterdir():
            if process.name.isdecimal():
                kill_holder(process, path)
        return int(not freed(lock))


if __name__ == "__main__":
    sys.exit(wait_lock(Path(sys.argv[1]), sys.argv[2]))
