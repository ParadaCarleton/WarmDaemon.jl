#!/usr/bin/env bash
# usage: install.sh BOX REPO   (BOX is box-a, box-mac, box-b or laptop; REPO is a jj workspace with a warmd.toml)
# Install warmd on BOX and restart the daemon of REPO there. Copies the tracked files of this checkout to
# BOX:~/.local/share/warmd, and those of REPO to the daemon's tree, so the daemon never starts on a tree that lacks a
# hashed file. Systemd boxes get the user unit warmd@NAME, enabled and restarted; the local machine's runs in background.slice
# under MemoryHigh=18G. Other boxes (box-b) get a new shell loop over `warmd daemon NAME`. Refuses while a client holds the daemon's lock.
# Refuses unless this checkout's files equal main's and main equals GitHub's, and prints the main commit it installs.
set -euo pipefail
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
run() { if [ "$box" = laptop ]; then bash -c "$1"; else ssh "$box" "$1"; fi; }
target() { if [ "$box" = laptop ]; then echo "$HOME/$1/"; else echo "$box:$1/"; fi; }
manager=$(run 'systemctl --user is-system-running 2> /dev/null || true')
unit_box=false
[[ $manager =~ ^(running|degraded|starting|initializing)$ ]] && unit_box=true
# Regression: a shell without the user bus read "offline" on the local machine and started a loop outside the unit's memory cap.
$unit_box || run 'test ! -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/systemd/private"' ||
    refuse "$box runs a systemd user manager this shell cannot reach; install from a shell with the user bus"
# The loops of earlier installs: this home's lock of this daemon, or the Python `warmd loop` of older ones.
end_loops="for pid in \$(pgrep -f \"^flock -n \$HOME/$state/loop.lock |bin/warmd loop $name\$\"); do kill -TERM -- -\$pid; done"
run "mkdir -p ~/$code.new ~/$state/tree ~/.local/bin ~/.config/systemd/user && touch ~/$state/lock"
# Hold the client lock until the script exits: a client holds it for its whole job, which a restart would kill.
# The holder ends when its stdin closes, which releases the lock.
coproc HOLDER { run "flock -n ~/$state/lock sh -c 'echo held; cat > /dev/null'"; }
trap '[ -z "${HOLDER_PID:-}" ] || kill "$HOLDER_PID" 2>/dev/null || true' EXIT
read -r held <&"${HOLDER[0]}" || true
[ "${held:-}" = held ] || { echo "install: a warmd client holds ~/$state/lock; rerun install after its job" >&2; exit 1; }
# A fresh copy, swapped in whole: a file deleted here leaves no stale copy in the code hash.
(cd "$here" && jj file list) | rsync -a --files-from=- "$here/" "$(target $code.new)"
run "rm -rf ~/$code.old && { [ ! -e ~/$code ] || mv ~/$code ~/$code.old; } && mv ~/$code.new ~/$code && rm -rf ~/$code.old && chmod +x ~/$code/bin/warmd && ln -sf ~/$code/bin/warmd ~/.local/bin/warmd"
(cd "$repo" && jj file list) | rsync -a --files-from=- "$repo/" "$(target "$state/tree")"
if $unit_box; then
    unit=$(cat "$here/systemd/warmd@.service")
    [ "$box" = laptop ] && unit=$(sed 's/^\[Service\]$/[Service]\nSlice=background.slice\nMemoryHigh=18G/' <<<"$unit")
    # A loop left by an earlier install would race the unit for the socket, outside its memory cap.
    run "$end_loops; printf '%s\n' '$unit' > ~/.config/systemd/user/warmd@.service && systemctl --user daemon-reload && systemctl --user enable warmd@$name && systemctl --user restart warmd@$name"
else
    # setsid makes flock lead the loop's process group, so one kill ends it, its daemon start and the server.
    run "$end_loops; sleep 2; setsid nohup flock -n ~/$state/loop.lock sh -c 'while :; do WARMD_SUPERVISED=1 ~/$code/bin/warmd daemon $name; sleep 20; done' > ~/$state/loop.log 2>&1 < /dev/null &"
fi
