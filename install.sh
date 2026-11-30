#!/usr/bin/env bash
#
# install.sh — put the bonsai-pi launcher on PATH as `pi`.
#
#   ./install.sh              # link $REPO/scripts/bonsai-pi -> $HOME/.local/bin/pi
#   ./install.sh uninstall    # remove the link (refuses to touch non-symlinks)
#
# Installs a symlink, not a copy: scripts/bonsai-pi stays the single source
# of truth, and edits land without re-running this.
#
# No cd dance is needed: bonsai-pi resolves REPO_DIR from its own path and
# never changes directory, and `deno run -A npm:@...` is cwd-independent,
# so running `pi` from anywhere keeps whatever directory you invoked it in.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$REPO_DIR/scripts/bonsai-pi"
BIN_DIR="${HOME:-$PWD}/.local/bin"
TARGET="$BIN_DIR/pi"

if [ "${1:-}" = "uninstall" ]; then
    if [ -L "$TARGET" ]; then
        rm "$TARGET"
        echo "removed $TARGET"
    else
        echo "no symlink at $TARGET; refusing to touch it" >&2
        exit 1
    fi
    exit 0
fi

if [ ! -f "$LAUNCHER" ]; then
    echo "missing launcher: $LAUNCHER" >&2
    exit 1
fi
if [ ! -x "$LAUNCHER" ]; then
    echo "$LAUNCHER is not executable (chmod +x and re-run)" >&2
    exit 1
fi

# Refuse to clobber anything we didn't create.
if [ -L "$TARGET" ]; then
    if [ "$(readlink -f "$TARGET")" = "$LAUNCHER" ]; then
        echo "already installed: $TARGET -> $LAUNCHER"
        exit 0
    fi
    echo "refusing to overwrite $TARGET (existing symlink to something else)" >&2
    exit 1
elif [ -e "$TARGET" ]; then
    echo "refusing to overwrite existing file $TARGET" >&2
    exit 1
fi

mkdir -p "$BIN_DIR"
ln -s "$LAUNCHER" "$TARGET"
echo "installed: $TARGET -> $LAUNCHER"

# Follow the link; -x must hold on the resolved launcher or the install is useless.
if [ ! -x "$TARGET" ]; then
    echo "error: installed link not resolvable/executable: $TARGET" >&2
    exit 1
fi

# Warn (do not fail) if the bin dir isn't on PATH — the install is still
# valid, just needs a shell restart or PATH export.
if ! case ":$PATH:" in
        *":$BIN_DIR:"*) exit 0 ;;
        *) exit 1 ;;
    esac; then
    echo "warning: $BIN_DIR is not in PATH. Add:" >&2
    echo "  export PATH=$BIN_DIR:\$PATH" >&2
fi
