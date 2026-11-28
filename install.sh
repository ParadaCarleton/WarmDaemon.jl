#!/usr/bin/env bash
# usage: install.sh BOX REPO   (BOX is box-a, box-mac, box-b or laptop; REPO is a jj workspace with a warmd.toml)
# Install warmd on BOX and restart the daemon of REPO there. Copies the tracked files of this checkout to
# BOX:~/.local/share/warmd, and those of REPO to the daemon's tree, so the daemon never starts on a tree that lacks a
# hashed file. Systemd boxes get the user unit warmd@NAME, enabled and restarted; the local machine's runs in background.slice
# under MemoryHigh=18G. Other boxes (box-b) get a new `warmd loop NAME`. Refuses while a client holds the daemon's lock.
set -euo pipefail
box=$1
repo=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
name=$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["name"])' "$repo/warmd.toml")
code=.local/share/warmd
state=.local/state/warmd/$name
run() { if [ "$box" = laptop ]; then bash -c "$1"; else ssh "$box" "$1"; fi; }
target() { if [ "$box" = laptop ]; then echo "$HOME/$1/"; else echo "$box:$1/"; fi; }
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
manager=$(run 'systemctl --user is-system-running 2> /dev/null || true')
if [[ $manager =~ ^(running|degraded|starting|initializing)$ ]]; then
    unit=$(cat "$here/systemd/warmd@.service")
    [ "$box" = laptop ] && unit=$(sed 's/^\[Service\]$/[Service]\nSlice=background.slice\nMemoryHigh=18G/' <<<"$unit")
    run "printf '%s\n' '$unit' > ~/.config/systemd/user/warmd@.service && systemctl --user daemon-reload && systemctl --user enable warmd@$name && systemctl --user restart warmd@$name"
else
    # setsid makes the loop lead its process group, so one kill ends it, its daemon start and the server.
    run "for pid in \$(pgrep -f 'bin/warmd loop $name\$'); do kill -TERM -- -\$pid; done; sleep 2; setsid nohup ~/$code/bin/warmd loop $name > ~/$state/loop.log 2>&1 < /dev/null &"
fi
