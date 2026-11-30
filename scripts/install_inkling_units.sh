#!/usr/bin/env bash
# Install both local-model units and their SELinux labels.
#
# Editing run_inkspren.sh or inkling_ready.sh creates a new inode with the
# parent directory's user_home_t label. systemd then fails with 203/EXEC
# "Permission denied" and, with Type=simple, ExecStartPost keeps polling.
# Re-run this after any edit to either launcher.
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd "$(dirname "$SELF")/.." && pwd)"
SUDO="${SUDO:-sudo}"

for unit in local-models.service local-models-inkling.service local-models-gateway.service; do
    "$SUDO" install -m 644 "$REPO_DIR/scripts/systemd/$unit" "/etc/systemd/system/$unit"
    echo "installed /etc/systemd/system/$unit" >&2
done

for script in scripts/run_inkspren.sh scripts/inkling_ready.sh scripts/run_switchyard_inkling.sh; do
    path="$REPO_DIR/$script"
    "$SUDO" semanage fcontext -a -t bin_t "$path" 2>/dev/null ||
        "$SUDO" semanage fcontext -m -t bin_t "$path"
    "$SUDO" restorecon -v "$path"
done

"$SUDO" systemctl daemon-reload
echo "next: scripts/local-models-use inkling   # or bonsai" >&2
