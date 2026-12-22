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


def holds(process: Path, lock_id: str) -> bool:
    """Check whether a supervised process has an exclusive flock on this inode."""
    try:
        supervised = b"WARMD_SUPERVISED=1" in (process / "environ").read_bytes().split(b"\0")
        if not supervised:
            return False
        for file in (process / "fdinfo").iterdir():
            try:
                lines = file.read_text(encoding="ascii").splitlines()
            except (FileNotFoundError, ProcessLookupError):
                continue
            for line in lines:
                fields = line.split()
                if fields[:1] == ["lock:"] and fields[2:5] == ["FLOCK", "ADVISORY", "WRITE"] and fields[6:7] == [lock_id]:
                    return True
        return False
    except (FileNotFoundError, ProcessLookupError):
        return False


def kill_holder(process: Path, lock_id: str, path: Path) -> None:
    """Inspect and signal the same process through its proc directory descriptor."""
    try:
        if process.stat().st_uid != os.geteuid():
            return
        descriptor = os.open(process, os.O_RDONLY | os.O_DIRECTORY)
    except (FileNotFoundError, ProcessLookupError):
        return
    except PermissionError as problem:
        print(f"install: cannot inspect process {process.name}: {problem}", file=sys.stderr)
        return
    try:
        try:
            holder = holds(Path("/proc/self/fd") / str(descriptor), lock_id)
        except PermissionError as problem:
            print(f"install: cannot inspect process {process.name}: {problem}", file=sys.stderr)
            return
        if holder:
            signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            print(f"install: process {process.name} still holds {path}; sent SIGKILL", file=sys.stderr)
    except ProcessLookupError:
        return
    finally:
        os.close(descriptor)


def wait_lock(path: Path, system: str) -> int:
    """Wait for the lock. Recover a daemon lock held after a Linux shutdown."""
    recover = system == "Linux" and path.name == "daemon.lock"
    path = path.expanduser().resolve()
    with path.open("a") as lock:
        if freed(lock):
            return 0
        if not recover:
            return 1
        stat = os.fstat(lock.fileno())
        lock_id = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
        for process in Path("/proc").iterdir():
            if process.name.isdecimal():
                kill_holder(process, lock_id, path)
        return int(not freed(lock))


if __name__ == "__main__":
    sys.exit(wait_lock(Path(sys.argv[1]), sys.argv[2]))
