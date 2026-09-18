#!/usr/bin/env python3
"""Retag the mislabelled 2-bit tensor in a published PrismML dspark drafter.

The bug, precisely:

`prism-ml/Ternary-Bonsai-27B-gguf` ships `Ternary-Bonsai-27B-dspark-Q4_1.gguf`
(sha256 c4810091d244eddc..., 1946393568 bytes) whose `token_embd.weight` is
*labelled* `GGML_TYPE_Q2_0` (42) but *laid out* as `GGML_TYPE_PQ2_0` (142).
Those two types have different block geometries in the fork:

    type 42  Q2_0   QK=64   -> 18 bytes per 64 elements  = 36 B per 128
    type 142 PQ2_0  QK=128  -> 34 bytes per 128 elements

so the loader computes a 357,580,800-byte extent for a tensor the file only
allocated 337,715,200 bytes for, and every subsequent tensor offset is wrong by
the accumulating difference. It fails at load with:

    gguf_init_from_reader: tensor 'dspark.fc.weight' has offset 337718592,
                           expected 357584192

This is not a ROCm or HIP problem, and it is not our build: the *published
release binary* fails identically. Retagging that one tensor makes the whole
file self-consistent -- all 79 tensor offsets line up, verified below before
anything is written.

What this does NOT establish: that the 34-byte payload decodes to the values the
drafter was trained with. Offset consistency proves the *size* is right, not the
semantics -- PQ2_0 and Q2_0 could in principle differ in more than block size.
The check for that is behavioural: if the embedding decoded to garbage, the
drafter would propose nonsense and the acceptance rate would collapse to ~0.
Treat a healthy acceptance rate as the confirmation.

Usage:
    python3 scripts/patch_dspark_gguf.py IN.gguf OUT.gguf [--force]
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

QK2_0, SZ2_0 = 64, 18      # GGML_TYPE_Q2_0  (42)
QK_PQ2_0, SZ_PQ2_0 = 128, 34  # GGML_TYPE_PQ2_0 (142)

# elem-count -> bytes, for the types this file actually uses. Deliberately
# small: a type this table does not know is reported, not guessed at.
SIZES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    3: (32, 20),    # Q4_1
    6: (32, 34),    # Q8_0
    28: (1, 2),     # BF16
    30: (1, 2),     # BF16 (alt id in some builds)
    42: (QK2_0, SZ2_0),
    142: (QK_PQ2_0, SZ_PQ2_0),
}

GGUF_MAGIC = b"GGUF"
ALIGNMENT = 32


def _read(r, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, r.read(n))


def _read_str(r) -> str:
    (n,) = _read(r, "<Q")
    return r.read(n).decode("utf-8", "replace")


SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(r, t: int) -> None:
    if t == 8:
        _read_str(r)
    elif t == 9:
        (et,) = _read(r, "<I")
        (n,) = _read(r, "<Q")
        if et == 8:
            for _ in range(n):
                _read_str(r)
        else:
            r.seek(n * SCALAR[et], os.SEEK_CUR)
    else:
        r.seek(SCALAR[t], os.SEEK_CUR)


def parse(path: str):
    """Return (tensor_info, type_field_positions, header_end)."""
    with open(path, "rb") as r:
        if r.read(4) != GGUF_MAGIC:
            raise SystemExit(f"{path}: not a GGUF file")
        _read(r, "<I")  # version
        (n_tensors,) = _read(r, "<Q")
        (n_kv,) = _read(r, "<Q")

        for _ in range(n_kv):
            _read_str(r)
            (t,) = _read(r, "<I")
            _skip_value(r, t)

        tensors = []
        for _ in range(n_tensors):
            name = _read_str(r)
            (nd,) = _read(r, "<I")
            dims = [_read(r, "<Q")[0] for _ in range(nd)]
            type_pos = r.tell()
            (ty,) = _read(r, "<I")
            (off,) = _read(r, "<Q")
            tensors.append({"name": name, "type": ty, "dims": dims, "off": off, "type_pos": type_pos})
        return tensors, r.tell()


def n_elements(dims) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def align(x: int, a: int = ALIGNMENT) -> int:
    return (x + a - 1) // a * a


def check(tensors, retag: set[int]) -> list[str]:
    """Recompute the data-section layout; return a list of mismatches."""
    bad, run = [], 0
    for t in tensors:
        ty = 142 if t["name"] in retag and t["type"] == 42 else t["type"]
        if ty not in SIZES:
            bad.append(f"{t['name']}: type {ty} not in the size table")
            continue
        be, bb = SIZES[ty]
        n = n_elements(t["dims"])
        nbytes = n // be * bb
        if t["off"] != run:
            bad.append(f"{t['name']}: offset {t['off']} != expected {run} (delta {t['off'] - run})")
        run = align(t["off"] + nbytes)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--force", action="store_true", help="overwrite dst if it exists")
    args = ap.parse_args(argv)

    if os.path.exists(args.dst) and not args.force:
        print(f"{args.dst} exists; pass --force to overwrite", file=sys.stderr)
        return 2

    tensors, _ = parse(args.src)

    # Which tensors look mislabelled? A tensor qualifies only if its *allocated*
    # extent matches PQ2_0's geometry and not its declared type's. Decided by
    # the file's own offsets, never by assumption, so a correct file is a no-op.
    candidates = []
    for i, t in enumerate(tensors):
        if t["type"] != 42:
            continue
        n = n_elements(t["dims"])
        declared = n // QK2_0 * SZ2_0
        # extent actually allocated = distance to the next tensor's offset
        nxt = min((o["off"] for o in tensors if o["off"] > t["off"]), default=None)
        if nxt is None:
            continue
        actual = nxt - t["off"]
        if actual != declared and actual == n // QK_PQ2_0 * SZ_PQ2_0:
            candidates.append((i, t["name"], declared, actual))

    if not candidates:
        before = check(tensors, set())
        if before:
            print("no mislabelled tensor found, but the file is still inconsistent:", file=sys.stderr)
            for b in before[:5]:
                print("  " + b, file=sys.stderr)
            return 1
        print("nothing to do: every tensor offset is already consistent")
        return 0

    for i, name, declared, actual in candidates:
        print(f"mislabelled: {name}  declared Q2_0 extent {declared}  actually allocated {actual}")

    retag = {name for _, name, _, _ in candidates}
    after = check(tensors, retag)
    if after:
        print("refusing to write: retagging does not reconcile the file:", file=sys.stderr)
        for b in after[:5]:
            print("  " + b, file=sys.stderr)
        return 1
    print(f"verified: after retagging {len(retag)} tensor(s), all {len(tensors)} offsets are consistent")

    with open(args.src, "rb") as r, open(args.dst, "wb") as w:
        data = bytearray(r.read())
    for i, name, _, _ in candidates:
        pos = tensors[i]["type_pos"]
        struct.pack_into("<I", data, pos, 142)
    with open(args.dst, "wb") as w:
        w.write(data)
    print(f"wrote {args.dst} ({len(data)} bytes; original untouched at {args.src})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
