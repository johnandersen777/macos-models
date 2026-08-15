#!/usr/bin/env python3
"""Download a GGUF model from HuggingFace into ./models for fully-offline use.

Idempotent: skips files already present with matching size. Re-run anytime.

Usage:
    MODEL_REPO="unsloth/Qwen3.8-27B-GGUF" \
    MODEL_PATTERN="UD-IQ2_XXS" \
    python3 scripts/download_model.py

Needs huggingface_hub:  uv run --with huggingface_hub python3 scripts/download_model.py
"""
import os
import sys

from huggingface_hub import list_repo_files, hf_hub_download, snapshot_download

REPO = os.environ.get("MODEL_REPO", "unsloth/Qwen3.8-27B-GGUF")
# Default quant: UD-Q3_K_XL (12.5 GiB) — best quality that fully offloads to
# the 18 GB Metal device on a 24 GB Mac. Alternatives: UD-IQ2_XXS (8.4 GiB,
# max headroom), Q3_K_M (13.8 GiB), Q4_K_M (15.9 GiB — does not fit fully).
PATTERN = os.environ.get("MODEL_PATTERN", "UD-Q3_K_XL")
MODELS_DIR = os.path.abspath(
    os.environ.get(
        "MODELS_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"),
    )
)

os.makedirs(MODELS_DIR, exist_ok=True)


def human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PiB"


def main() -> None:
    print(f"repo     : {REPO}")
    print(f"pattern  : {PATTERN}")
    print(f"dest     : {MODELS_DIR}")

    files = list_repo_files(REPO)
    matches = [f for f in files if PATTERN in f and f.endswith(".gguf")]
    if not matches:
        print("no matching .gguf files found; repo files:")
        for f in sorted(files):
            print("  ", f)
        sys.exit(1)

    print(f"matching : {matches}")
    for f in sorted(matches):
        local = os.path.join(MODELS_DIR, os.path.basename(f))
        if os.path.exists(local) and os.path.getsize(local) > 0:
            print(f"SKIP     : {local} (already present, {human(os.path.getsize(local))})")
            continue
        print(f"GET      : {f}")
        out = hf_hub_download(REPO, f, local_dir=MODELS_DIR)
        print(f"DONE     : {out} ({human(os.path.getsize(out))})")

    print("ALL DONE")


if __name__ == "__main__":
    main()
