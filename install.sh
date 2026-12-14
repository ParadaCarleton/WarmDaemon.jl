#!/usr/bin/env bash
# usage: install.sh BOX REPO   (BOX is an ssh host or localhost; REPO is a jj workspace with a warmd.toml)
# Needs bash 4's coproc on this machine.
# Install warmd on BOX and restart the daemon of REPO there. Copies the tracked files of this checkout to
# BOX:~/.local/share/warmd, and those of REPO to the daemon's tree, so the daemon never starts on a tree that lacks a
# hashed file. Systemd boxes get the user unit warmd@NAME, enabled and restarted; put limits such as MemoryHigh in a
# drop-in under ~/.config/systemd/user/warmd@.service.d. Other boxes get a shell loop over `warmd daemon NAME`.
# Refuses while a client holds the daemon's lock.
# Refuses unless this checkout's files equal main's and main equals GitHub's, and prints the main commit it installs.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: install.sh BOX REPO" >&2; exit 64; }
box=$1
repo=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
# Regression: a default workspace left on an old commit put that old warmd on every box. A stale local main is the same fault.
# Each jj call refuses on failure: `set -e` ignores a failed `$(...)` inside `[ ]` or `echo` arguments.
refuse() { echo "install: $1" >&2; exit 1; }
(cd "$here" && jj git fetch --quiet --remote origin) || refuse "jj git fetch failed in $here; install needs GitHub's main"
local_main=$(cd "$here" && jj log --no-graph -r main -T commit_id) || refuse "$here has no main"
github_main=$(cd "$here" && jj log --no-graph -r main@origin -T commit_id) || refuse "$here has no main@origin"
[ "$local_main" = "$github_main" ] || refuse "main $local_main differs from main@origin $github_main; move main to GitHub's"
changes=$(cd "$here" && jj diff --from main --to @ --summary) || refuse "jj diff failed in $here"
[ -z "$changes" ] || refuse "$here differs from main; install from a workspace at main (jj new main)"
installed=$(cd "$here" && jj log --no-graph -r main -T 'commit_id.short(8) ++ " " ++ description.first_line()') || refuse "jj log failed in $here"
echo "install: warmd $installed on $box"
name=$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["name"])' "$repo/warmd.toml")
code=.local/share/warmd
state=.local/state/warmd/$name
run() { if [ "$box" = localhost ]; then bash -c "$1"; else ssh "$box" "$1"; fi; }
target() { if [ "$box" = localhost ]; then echo "$HOME/$1/"; else echo "$box:$1/"; fi; }
system=$(run 'uname')
manager=$(run 'systemctl --user is-system-running 2> /dev/null || true')
unit_box=false
[[ $manager =~ ^(running|degraded|starting|initializing)$ ]] && unit_box=true
mac_box=false
[ "$system" = Darwin ] && mac_box=true
agent_path='$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.juliaup/bin:/usr/local/bin:/usr/bin:/bin'
# The agent finds python3 as the daemon's shebang does, by its PATH; the daemon needs tomllib (Python 3.11 or later).
# Checked before install changes anything.
! $mac_box || run "PATH=\"$agent_path\" python3 -c 'import tomllib'" || refuse "$box has no python3 3.11 or later on the agent's PATH (uv python install, then link it in ~/.local/bin)"
# Regression: a shell without the user bus read "offline" and started a loop outside the unit's memory cap.
$unit_box || $mac_box || run 'test ! -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/systemd/private"' ||
    refuse "$box runs a systemd user manager this shell cannot reach; install from a shell with the user bus"
loop_command="while :; do WARMD_SUPERVISED=1 ~/$code/bin/warmd daemon $name; sleep 20; done"
# End loops from this install home. A shell without its flock parent still has its original HOME.
end_loops="python3 - '$state/loop.lock' '$code/bin/warmd' '$name' '$loop_command' <<'PY'
import os
import signal
import subprocess
import sys
from pathlib import Path

lock, client, name, loop_command = sys.argv[1:]
home = Path(os.environ['HOME'])
flock = f'flock -n {home / lock} '
legacy = f'{home / client} loop {name}'
shell = f'sh -c {loop_command}'
processes = subprocess.run(['ps', '-ww', '-u', str(os.geteuid()), '-o', 'pid=,pgid=,sid=,args='],
                           text=True, stdout=subprocess.PIPE, check=True)
groups: set[int] = set()
for row in processes.stdout.splitlines():
    pid, group, session, command = row.split(maxsplit=3)
    if group != session:
        continue
    if command == shell:
        try:
            environment = Path(f'/proc/{pid}/environ').read_bytes().split(b'\\0')
        except FileNotFoundError:
            continue
        if b'HOME=' + os.fsencode(home) not in environment:
            continue
    elif not command.startswith(flock):
        executable, _, arguments = command.partition(' ')
        if command != legacy and (Path(executable).name != 'python3' or arguments != legacy):
            continue
    groups.add(int(group))
for group in groups:
    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        pass
PY"
run "mkdir -p ~/$code.new ~/$state/tree ~/.local/bin ~/.config/systemd/user && touch ~/$state/lock"
$mac_box && run "mkdir -p ~/Library/LaunchAgents"
# Hold the client lock until the script exits: a client holds it for its whole job, which a restart would kill.
# The holder ends when its stdin closes, which releases the lock.
# A Mac has no `flock` command; its system Python takes the same lock.
hold="flock -n -E 75 ~/$state/lock sh -c 'echo held; cat > /dev/null'; code=\$?; [ \$code != 75 ] || echo busy; exit \$code"
# It answers `busy` for a held lock; any other failure shows its own error.
$mac_box && hold="PATH=\"$agent_path\" python3 -c 'import fcntl, os, sys
lock = open(os.path.expanduser(sys.argv[1]), \"a\")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(print(\"busy\"))
print(\"held\", flush=True)
sys.stdin.read()' ~/$state/lock"
coproc HOLDER { run "$hold"; }
trap '[ -z "${HOLDER_PID:-}" ] || kill "$HOLDER_PID" 2>/dev/null || true' EXIT
read -r held <&"${HOLDER[0]}" || true
[ "${held:-}" = held ] || [ "${held:-}" != busy ] || { echo "install: a warmd client holds ~/$state/lock; rerun install after its job" >&2; exit 1; }
[ "${held:-}" = held ] || { echo "install: the lock holder on $box failed; its error is above" >&2; exit 1; }
status_python=python3
$mac_box && status_python="PATH=\"$agent_path\" python3"
serving=$(run "$status_python - \"\$HOME/$state/status\" <<'PY'
import sys
import tomllib
from pathlib import Path

status = Path(sys.argv[1])
try:
    with status.open('rb') as stream:
        pid = tomllib.load(stream).get('pid')
except FileNotFoundError:
    sys.exit(0)
if type(pid) is not int or pid <= 0:
    sys.exit(f'{status} needs a positive integer pid')
print(pid)
PY") || refuse "could not read the previous daemon status on $box"
# A fresh copy, swapped in whole: a file deleted here leaves no stale copy in the code hash.
(cd "$here" && jj file list) | rsync -a --files-from=- "$here/" "$(target $code.new)"
run "rm -rf ~/$code.old && { [ ! -e ~/$code ] || mv ~/$code ~/$code.old; } && mv ~/$code.new ~/$code && rm -rf ~/$code.old && chmod +x ~/$code/bin/warmd && ln -sf ~/$code/bin/warmd ~/.local/bin/warmd"
(cd "$repo" && jj file list) | rsync -a --files-from=- "$repo/" "$(target "$state/tree")"
if ! $mac_box; then
    run "$end_loops" || refuse "could not retire earlier warmd loops for $name on $box"
fi
if $mac_box; then
    agent=$(<"$here/launchd/warmd.plist")
    agent=${agent//__NAME__/$name}
    agent=${agent//__PATH__/$agent_path}

    label=dev.warmd.$name
    run "printf '%s\n' '$agent' > ~/Library/LaunchAgents/$label.plist && { launchctl bootout user/\$(id -u)/$label 2> /dev/null; launchctl bootstrap user/\$(id -u) ~/Library/LaunchAgents/$label.plist; }"
elif $unit_box; then
    unit=$(cat "$here/systemd/warmd@.service")
    run "printf '%s\n' '$unit' > ~/.config/systemd/user/warmd@.service && systemctl --user daemon-reload && systemctl --user enable warmd@$name && systemctl --user restart warmd@$name"
else
    # setsid makes flock lead the loop's process group, so one kill ends it, its daemon start and the server.
    run "sleep 2; setsid nohup flock -n ~/$state/loop.lock sh -c '$loop_command' > ~/$state/loop.log 2>&1 < /dev/null &"
fi
# A daemon keeps the code it started with, and clients keep using it: an install that leaves it running changed nothing.
if [ -n "$serving" ]; then
    run "$status_python - '$serving' <<'PY'
import os
import sys
import time
from pathlib import Path

pid = int(sys.argv[1])
stat = Path(f'/proc/{pid}/stat')
deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
        if sys.platform == 'linux' and stat.read_bytes().rsplit(b')', 1)[1].split()[0] == b'Z':
            sys.exit(0)
    except (FileNotFoundError, ProcessLookupError):
        sys.exit(0)
    time.sleep(0.2)
sys.exit(1)
PY" || refuse "daemon $serving on $box still runs the old warmd; end it and its supervisor, then rerun install"
fi
