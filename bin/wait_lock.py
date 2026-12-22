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
    """Check whether a supervised process has the lock file open."""
    try:
        supervised = b"WARMD_SUPERVISED=1" in (process / "environ").read_bytes().split(b"\0")
        return supervised and any(file.resolve() == path for file in (process / "fd").iterdir())
    except OSError:
        return False


def wait_lock(path: Path) -> int:
    """Wait for the old daemon to release its lock. End holders after the first wait."""
    path = path.expanduser().resolve()
    with path.open("a") as lock:
        if freed(lock):
            return 0
        for process in Path("/proc").glob("[0-9]*"):
            if holds(process, path):
                print(f"install: process {process.name} ignored SIGTERM and holds {path}; killing it", file=sys.stderr)
                try:
                    os.kill(int(process.name), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return int(not freed(lock))


if __name__ == "__main__":
    sys.exit(wait_lock(Path(sys.argv[1])))
