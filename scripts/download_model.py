#!/usr/bin/env python3
"""Download a GGUF model from HuggingFace into ./models for fully-offline use.

Idempotent: skips files already present *at the expected byte size*. Re-run
anytime to verify or repair a partial download.

The default is the PrismML ternary Bonsai pack:

    prism-ml/Ternary-Bonsai-2-27B-gguf   PQ2_0   (7.21 GB)

Both ternary packs need the PrismML fork of llama.cpp — stock llama.cpp
rejects `PQ2_0`/`PTQ1_0` as unknown types, and silently produces garbage from
the dev repo's `Q2_0` file. See README for the fork.

Packing choice is workload-dependent:

    PQ2_0   2.13 bpw, 7.21 GB — faster prompt processing everywhere, faster
            decode on H100/A100/Blackwell. The right pick when VRAM allows.
    PTQ1_0  1.75 bpw, 5.95 GB — faster decode on Ada/L4 and the pick when
            memory is tight. Saves ~1.3 GB for the KV cache.

Override with env vars, e.g.:

    MODEL_PATTERN=PTQ1_0 python3 scripts/download_model.py
    MODEL_REPO=unsloth/Qwen3.8-27B-GGUF MODEL_PATTERN=UD-IQ2_XXS \\
        python3 scripts/download_model.py

Add `--mmproj` to also fetch the vision tower (needed only for image input).

Needs huggingface_hub:  uv run --with huggingface_hub python3 scripts/download_model.py
"""
import argparse
import os
import sys

from huggingface_hub import HfApi, hf_hub_download

# Packing -> (repo, filename pattern). PTQ1_0 exists because it is the pick
# under memory pressure; QUANT=PATTERN is still the override env var name.
DEFAULT_REPO = "prism-ml/Ternary-Bonsai-2-27B-gguf"
PACKS = {
    "PQ2_0": ("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-PQ2_0.gguf"),
    "PTQ1_0": ("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
}

# Vision tower packs, only fetched with --mmproj.
MMPROJ = {
    "q8_0": "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
    "bf16": "Ternary-Bonsai-2-27B-mmproj-BF16.gguf",
}

PATTERN = os.environ.get("MODEL_PATTERN", "PQ2_0")
REPO = os.environ.get("MODEL_REPO", DEFAULT_REPO)
MODELS_DIR = os.path.abspath(
    os.environ.get(
        "MODELS_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"),
    )
)


def human(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PiB"


def repo_files(repo: str) -> dict[str, int]:
    """Map filename -> size in bytes, straight from the HF API."""
    info = HfApi().model_info(repo, files_metadata=True)
    return {s.rfilename: (s.size or 0) for s in (info.siblings or [])}


def fetch(repo: str, filename: str, expected: int) -> bool:
    """Download one file, skipping it when the local copy is already complete.

    Returns True when the file is verified present, False when it could not be.
    """
    local = os.path.join(MODELS_DIR, os.path.basename(filename))
    if os.path.exists(local):
        have = os.path.getsize(local)
        if expected and have == expected:
            print(f"SKIP     : {local} (complete, {human(have)})")
            return True
        print(f"PARTIAL  : {local} ({human(have)} of {human(expected)}) — refetching")
    print(f"GET      : {filename}")
    hf_hub_download(repo, filename, local_dir=MODELS_DIR)
    have = os.path.getsize(local)
    if expected and have != expected:
        print(f"WARN     : {local} is {human(have)}, expected {human(expected)}")
        return False
    print(f"DONE     : {local} ({human(have)})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mmproj",
        nargs="?",
        const="q8_0",
        choices=sorted(MMPROJ),
        help="also fetch the vision tower (default pack when flag given: q8_0)",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the repo's files and exit"
    )
    args = parser.parse_args()

    print(f"repo     : {REPO}")
    print(f"pattern  : {PATTERN}")
    print(f"dest     : {MODELS_DIR}")
    os.makedirs(MODELS_DIR, exist_ok=True)

    try:
        sizes = repo_files(REPO)
    except Exception as exc:  # noqa: BLE001 - surface the HF error verbatim
        print(f"could not read repo {REPO}: {exc}", file=sys.stderr)
        return 1

    if args.list:
        for name, size in sorted(sizes.items()):
            print(f"  {name:<52} {human(size) if size else '?':>12}")
        return 0

    wanted = {
        name: size
        for name, size in sizes.items()
        if name.endswith(".gguf") and PATTERN in name and "mmproj" not in name
    }
    if not wanted:
        print(f"no .gguf matching {PATTERN!r} in {REPO}; available:")
        for name in sorted(sizes):
            if name.endswith(".gguf"):
                print(f"  {name}")
        return 1

    if args.mmproj:
        pack = MMPROJ[args.mmproj]
        if pack not in sizes:
            print(f"missing {pack} in {REPO}", file=sys.stderr)
            return 1
        wanted[pack] = sizes[pack]

    ok = True
    for name in sorted(wanted):
        ok &= fetch(REPO, name, wanted[name])

    print("ALL DONE" if ok else "INCOMPLETE — re-run to retry")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
