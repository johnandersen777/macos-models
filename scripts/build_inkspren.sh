#!/usr/bin/env bash
# Build inkspren from the pinned submodule with the parent compatibility patch.
#
# Nix is intentionally not used: on this box the store is not writable by the
# user (nix store ping fails with EACCES on /nix/store/.links). System cargo and
# /opt/rocm/bin/hipcc 7.2.1 build the same feature set the flake documents.
#
# Usage:
#   scripts/build_inkspren.sh
#   INKSPREN_SKIP_PATCH=1 scripts/build_inkspren.sh   # upstream already has it
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd "$(dirname "$SELF")/.." && pwd)"
INKSPREN_DIR="${INKSPREN_DIR:-$REPO_DIR/inkspren}"
PATCH="${INKSPREN_PATCH:-$REPO_DIR/patches/0001-inkling-serve-client-compat.patch}"

if [[ ! -d "$INKSPREN_DIR/.git" && ! -f "$INKSPREN_DIR/.git" ]]; then
    echo "not an inkspren checkout: $INKSPREN_DIR" >&2
    exit 1
fi

if [[ "${INKSPREN_SKIP_PATCH:-0}" != "1" ]]; then
    if [[ ! -f "$PATCH" ]]; then
        echo "missing patch: $PATCH" >&2
        exit 1
    fi
    if git -C "$INKSPREN_DIR" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
        echo "patch already applied: $(basename "$PATCH")" >&2
    elif git -C "$INKSPREN_DIR" apply --check "$PATCH"; then
        git -C "$INKSPREN_DIR" apply "$PATCH"
        echo "applied patch: $(basename "$PATCH")" >&2
    else
        echo "patch does not apply cleanly; submodule has other changes:" >&2
        git -C "$INKSPREN_DIR" status --short >&2
        exit 1
    fi
fi

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIPCC="${HIPCC:-$ROCM_PATH/bin/hipcc}"

command -v cargo >/dev/null || { echo "cargo not found" >&2; exit 1; }
[[ -x "$HIPCC" ]] || { echo "hipcc not executable: $HIPCC" >&2; exit 1; }

echo "cargo    : $(cargo --version)" >&2
echo "hipcc    : $HIPCC" >&2
echo "features : rocm,q4,iq3,serve,cartridge" >&2

cd "$INKSPREN_DIR"
cargo build --release --locked \
    --no-default-features --features rocm,q4,iq3,serve,cartridge

BIN="$INKSPREN_DIR/target/release/inkspren"
[[ -x "$BIN" ]] || { echo "build did not produce $BIN" >&2; exit 1; }

if command -v readelf >/dev/null; then
    echo "--- dynamic section ---" >&2
    readelf -d "$BIN" | grep -E 'NEEDED|RPATH|RUNPATH' >&2 || true
fi
if command -v ldd >/dev/null; then
    missing="$(ldd "$BIN" | grep 'not found' || true)"
    if [[ -n "$missing" ]]; then
        echo "unresolved runtime libraries:" >&2
        echo "$missing" >&2
        echo "set LD_LIBRARY_PATH=/opt/rocm/lib or patchelf --set-rpath" >&2
        exit 1
    fi
    ldd "$BIN" | grep -E 'amdhip|hsa|stdc' >&2 || true
fi

"$BIN" --help >/dev/null
echo "BIN=$BIN" >&2
sha256sum "$BIN" >&2
echo "BUILD OK" >&2
