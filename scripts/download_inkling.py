#!/usr/bin/env python3
"""Download the pinned Inkling 2 Mini assets inkspren needs.

Cache layout matches inkspren's local tier, so the engine finds every file
without network access:

    $INK_ASSET_CACHE/<sha256>/<filename>

Idempotent: a file is skipped only after its byte size and SHA-256 match the
pinned values. Partial files resume with HTTP Range. Re-run to repair.

Assets:
  iq3       11.66 GB  target weights (also the drafting-compatible target)
  mmproj     0.64 GB  vision projector
  dflash2    0.99 GB  preferred drafter
  dspark     0.64 GB  fallback drafter
  shortlist  256 KiB  DSpark proposal shortlist (not part of the weights)

Usage:
  python3 scripts/download_inkling.py --check
  python3 scripts/download_inkling.py
  python3 scripts/download_inkling.py --only iq3,mmproj
  python3 scripts/download_inkling.py --include-iq2   # 8.49 GB fallback

Needs no third-party packages. Set HF_TOKEN only if Hugging Face returns 401;
never put the token in a systemd unit or commit it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CHUNK = 8 * 1024 * 1024
TIMEOUT = 120
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "models" / "inkling-2-mini" / "assets"
MIB = 1024 * 1024
GIB = 1024 * MIB


@dataclass(frozen=True)
class Asset:
    key: str
    name: str
    sha256: str
    size: int
    repo: str | None = None
    rev: str | None = None
    url: str | None = None

    def download_url(self) -> str:
        if self.url:
            return self.url
        assert self.repo and self.rev
        return f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{self.name}"

    def source(self) -> str:
        if self.url:
            return self.url
        return f"{self.repo}@{self.rev}"


ASSETS: tuple[Asset, ...] = (
    Asset(
        key="iq3",
        name="Inkling-2-Mini-UD-IQ3_XXS.gguf",
        sha256="fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657",
        size=11_663_310_784,
        repo="unsloth/Inkling-2-Mini-GGUF",
        rev="8078d149286eec7193795413b9e0643da6d11fa1",
    ),
    Asset(
        key="mmproj",
        name="mmproj-F16.gguf",
        sha256="3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f",
        size=639_348_160,
        repo="unsloth/Inkling-2-Mini-GGUF",
        rev="8078d149286eec7193795413b9e0643da6d11fa1",
    ),
    Asset(
        key="dflash2",
        name="model.safetensors",
        sha256="217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
        size=989_975_616,
        repo="incoai/Inkling-2-Mini-DFlash2",
        rev="4f9088ea66c21f2b99ed657d1941c306b03e84d2",
    ),
    Asset(
        key="dspark",
        name="mtp.safetensors",
        sha256="7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
        size=635_801_416,
        repo="thinkingmachines/Inkling-2-Mini",
        rev="c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    ),
    Asset(
        key="shortlist",
        name="draft_shortlist.bin",
        sha256="6ce69b27d20cbc88a33b85b9acc73ddd35205d09256d207852d78feafeb412a5",
        size=262_144,
        url="https://raw.githubusercontent.com/Chromadera/nib/"
        "930d82ba93a5419cec05d7fae3d226fa4e19cf26/models/draft_shortlist.bin",
    ),
)

IQ2 = Asset(
    key="iq2",
    name="Inkling-2-Mini-UD-IQ2_XXS.gguf",
    sha256="2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544",
    size=8_486_237_632,
    repo="unsloth/Inkling-2-Mini-GGUF",
    rev="8078d149286eec7193795413b9e0643da6d11fa1",
)

# Files already on disk under an older name that are byte-identical.
LEGACY = {
    "mmproj": REPO_ROOT / "models" / "inkling-2-mini" / "mmproj-F16.gguf",
}


def human(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PiB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, asset: Asset) -> bool:
    if not path.is_file():
        return False
    have = path.stat().st_size
    if have != asset.size:
        return False
    return sha256_file(path) == asset.sha256


def target_path(dest: Path, asset: Asset) -> Path:
    return dest / asset.sha256 / asset.name


def adopt_legacy(dest: Path, asset: Asset) -> Path | None:
    """Hard-link a matching pre-existing file into the cache, else None."""
    old = LEGACY.get(asset.key)
    if old is None or not old.is_file():
        return None
    if old.stat().st_size != asset.size:
        return None
    print(f"VERIFY   : existing {old} ({human(asset.size)})", flush=True)
    if sha256_file(old) != asset.sha256:
        print(f"MISMATCH : {old}; will download instead", flush=True)
        return None
    target = target_path(dest, asset)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target if verified(target, asset) else None
    try:
        os.link(old, target)
        print(f"ADOPT    : {target} -> {old}", flush=True)
    except OSError:
        shutil.copyfile(old, target)
        print(f"COPY     : {target} <- {old}", flush=True)
    return target if verified(target, asset) else None


def progress(done: int, total: int, started: float, last: list[float]) -> None:
    now = time.monotonic()
    if now - last[0] < 5 and done != total:
        return
    last[0] = now
    rate = done / max(now - started, 1e-9)
    pct = 100.0 * done / total if total else 0.0
    print(
        f"  {pct:6.2f}%  {human(done)} / {human(total)}  {rate / MIB:6.2f} MiB/s",
        flush=True,
    )


def download(asset: Asset, dest: Path, token: str | None) -> bool:
    target = target_path(dest, asset)
    if verified(target, asset):
        print(f"SKIP     : {target} ({human(asset.size)})", flush=True)
        return True
    if target.exists():
        print(f"BAD      : {target} exists but fails pin; not deleting", flush=True)
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > asset.size:
        print(f"RESET    : {part} is larger than pinned size", flush=True)
        part.unlink()
        have = 0

    headers = {"User-Agent": "local-models-inkling-downloader/1"}
    # Never forward a Hugging Face token to GitHub raw or another host.
    host = (urllib.parse.urlparse(asset.download_url()).hostname or "").lower()
    if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {token}"
    if have:
        headers["Range"] = f"bytes={have}-"
        print(f"RESUME   : {asset.name} at {human(have)}", flush=True)
    else:
        print(f"GET      : {asset.name} ({human(asset.size)})", flush=True)

    request = urllib.request.Request(asset.download_url(), headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=TIMEOUT)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have == asset.size:
            response = None
        elif exc.code in (401, 403):
            print(
                f"HTTP {exc.code}: set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) "
                f"and retry: {asset.name}",
                file=sys.stderr,
                flush=True,
            )
            return False
        else:
            print(f"HTTP {exc.code}: {asset.name}: {exc.reason}", file=sys.stderr, flush=True)
            return False
    except urllib.error.URLError as exc:
        print(f"NETWORK  : {asset.name}: {exc.reason}", file=sys.stderr, flush=True)
        return False

    mode = "wb"
    if response is not None:
        if response.status == 206:
            mode = "ab"
        elif response.status == 200 and have:
            print(f"RESTART  : server ignored Range for {asset.name}", flush=True)
            have = 0
        elif response.status not in (200, 206):
            print(f"HTTP {response.status}: {asset.name}", file=sys.stderr, flush=True)
            return False

    started = time.monotonic()
    last = [0.0]
    done = have
    try:
        with part.open(mode) as fh:
            while True:
                block = response.read(CHUNK) if response is not None else b""
                if not block:
                    break
                fh.write(block)
                done += len(block)
                progress(done, asset.size, started, last)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        if response is not None:
            response.close()

    if done != asset.size:
        print(
            f"INCOMPLETE: {asset.name} has {human(done)} of {human(asset.size)}; "
            "re-run to resume",
            file=sys.stderr,
            flush=True,
        )
        return False

    print(f"HASH     : {asset.name}", flush=True)
    if sha256_file(part) != asset.sha256:
        print(
            f"SHA256   : mismatch for {asset.name}; partial kept at {part}",
            file=sys.stderr,
            flush=True,
        )
        return False

    os.replace(part, target)
    print(f"DONE     : {target} ({human(asset.size)})", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("INK_ASSET_CACHE", DEFAULT_DEST)),
        help=f"asset cache (default: $INK_ASSET_CACHE or {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated keys (iq3,mmproj,dflash2,dspark,shortlist,iq2)",
    )
    parser.add_argument("--include-iq2", action="store_true", help="also fetch the IQ2 fallback")
    parser.add_argument("--check", action="store_true", help="verify only; never download")
    args = parser.parse_args()

    chosen = list(ASSETS)
    if args.include_iq2:
        chosen.append(IQ2)
    if args.only:
        keys = {item.strip() for item in args.only.split(",") if item.strip()}
        known = {asset.key for asset in chosen}
        unknown = keys - known
        if unknown:
            print(f"unknown keys: {sorted(unknown)}; known: {sorted(known)}", file=sys.stderr)
            return 2
        chosen = [asset for asset in chosen if asset.key in keys]

    dest = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    print(f"dest     : {dest}", flush=True)
    print(f"assets   : {', '.join(asset.key for asset in chosen)}", flush=True)

    missing = [asset for asset in chosen if not verified(target_path(dest, asset), asset)]
    if not missing:
        print("ALL PRESENT", flush=True)
        _write_manifest(dest, chosen)
        return 0

    if args.check:
        for asset in missing:
            print(f"MISSING  : {asset.key} -> {target_path(dest, asset)}", flush=True)
        return 1

    need = sum(asset.size for asset in missing)
    free = shutil.disk_usage(dest).free
    print(f"need     : {human(need)}; free: {human(free)}", flush=True)
    if free < need + 1024 * MIB:
        print("not enough free disk; aborting", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    ok = True
    for asset in chosen:
        if not adopt_legacy(dest, asset):
            ok &= download(asset, dest, token)
        if not ok:
            break

    _write_manifest(dest, chosen)
    print("ALL DONE" if ok else "INCOMPLETE — re-run to resume", flush=True)
    return 0 if ok else 1


def _write_manifest(dest: Path, assets: list[Asset]) -> None:
    rows = []
    for asset in assets:
        path = target_path(dest, asset)
        rows.append(
            {
                "key": asset.key,
                "name": asset.name,
                "source": asset.source(),
                "sha256": asset.sha256,
                "bytes": asset.size,
                "path": str(path),
                "verified": verified(path, asset),
            }
        )
    manifest = dest / "manifest.json"
    manifest.write_text(json.dumps({"dest": str(dest), "assets": rows}, indent=2) + "\n")
    print(f"MANIFEST : {manifest}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
