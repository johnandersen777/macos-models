"""Runtime-environment record: make two runs distinguishable from their JSON.

A run's JSON has to identify the run without prose. Path alone does not: the
released launcher is a 17,896-byte stub and the kernels live in the
`libggml*.so` files beside it, so an A/B that compared the fat multi-arch
release against a local `-DAMDGPU_TARGETS=gfx1201` build and hashed only the
executable attributed an 8-9% difference to a patch when the ISA target was a
live confound. So this records, per run:

  * binary identity  -- sha256 of the executable *and of every library beside
    it*, `--version` output, resolved absolute path;
  * build recipe     -- sha256 over the cmake `-D` flags, read from the build
    tree's `CMakeCache.txt` when the binary lives in one, else parsed out of
    `scripts/build_prism.sh`;
  * model identity   -- sha256, size, and the GGUF header's `n_ctx_train` /
    file type / architecture, read byte-wise (no dependency, ~0.1 s);
  * environment      -- ROCm, amdgpu module, kernel, gfx target, CPU;
  * machine state    -- VRAM in use, the pids holding it, temperature, sclk and
    perf level, captured before and after the sweep.

Everything here is probed, never literal, and every probe is independent and
best-effort: a failing probe records `null` plus a reason under `errors` (a
dotted field path), because a benchmark must not die because `rocm-smi` had a
bad day. `collect()` itself cannot raise.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent

# The build recipe's source of truth. Read (never modified) to hash the cmake
# flags that produced a local build.
BUILD_SCRIPT = REPO / "scripts" / "build_prism.sh"

# cmake build trees to look for, in order. The first whose CMakeCache.txt
# exists AND that contains the binary being recorded wins; a cache belonging to
# some other build says nothing about this binary.
BUILD_DIR_CANDIDATES = (
    Path(os.environ.get("BUILD_DIR", "")) if os.environ.get("BUILD_DIR") else None,
    Path(os.environ.get("PRISM_SRC", Path.home() / "src" / "prism-llama-src")) / "build-ninja",
    Path(os.environ.get("PRISM_SRC", Path.home() / "src" / "prism-llama-src")) / "build",
)

# Per-file sha256 cache, keyed by path and invalidated on (size, mtime_ns).
# Hashing the model pack is ~7 GB and libggml-hip.so is ~650 MB, which is fine
# once but not once per invocation of a sweep. Lives under bench/results/
# (gitignored, regenerable). A cache is only as good as its key, so a file
# rewritten with the same size and the same nanosecond mtime would be missed;
# nothing in this workflow does that, and a rebuild moves the mtime.
CACHE_PATH = REPO / "bench" / "results" / ".env_record_cache.json"

HASH_CHUNK = 1 << 20
SUBPROCESS_TIMEOUT = 20.0
VERSION_TIMEOUT = 30.0
MAX_GGUF_BYTES = 512 * 1024 * 1024
MAX_GGUF_KEYS = 200_000
MAX_STRING_CHARS = 120

# GGML file types, from ggml.h. `general.file_type` is the cheap, in-header
# answer to "what quant is this"; a value outside this range is a fork-specific
# type and is recorded as the raw integer with a null name rather than guessed
# from the filename.
GGUF_FILE_TYPES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
    4: "MOSTLY_Q4_1_SOME_F16", 7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L", 14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS", 20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S", 22: "MOSTLY_IQ3_XS", 23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL", 26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M", 28: "MOSTLY_IQ2_S", 29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS", 31: "MOSTLY_IQ1_M", 32: "MOSTLY_BF16",
    33: "MOSTLY_Q4_0_4_4", 34: "MOSTLY_Q4_0_4_8", 35: "MOSTLY_Q4_0_8_8",
    36: "MOSTLY_TQ1_0", 37: "MOSTLY_TQ2_0", 38: "MOSTLY_IQ4_NL_4_4",
    39: "MOSTLY_IQ4_NL_4_8", 40: "MOSTLY_IQ4_NL_8_8",
}

# GGUF metadata to surface. Curated because the full table includes a 248k-entry
# tokenizer; these are the keys that describe the pack and its limits.
GGUF_KEYS = (
    "general.architecture", "general.name", "general.basename",
    "general.version", "general.size_label", "general.file_type",
    "general.quantization_version", "general.alignment",
)
GGUF_ARCH_SUFFIXES = (
    "context_length", "block_count", "embedding_length",
    "attention.head_count", "attention.head_count_kv",
)

# cmake cache keys that describe the build. The confound this exists to catch
# (AMDGPU_TARGETS=gfx1201 vs a fat multi-arch build) lives in AMDGPU_/GGML_HIP.
RECIPE_KEY_PREFIXES = (
    "AMDGPU_", "CMAKE_BUILD_TYPE", "CMAKE_C_FLAGS", "CMAKE_C_COMPILER",
    "CMAKE_CXX_FLAGS", "CMAKE_CXX_COMPILER", "CMAKE_EXE_LINKER_FLAGS",
    "CMAKE_HIP_", "CMAKE_SHARED_LINKER_FLAGS", "GGML_", "HIP_", "LLAMA_",
)

# Libraries whose contents are the actual kernels and llama.cpp logic. The
# launcher stub is not, which is the whole point of hashing these.
LIB_GLOBS = ("libggml*.so*", "libllama*.so*")

GGUF_FIXED: dict[int, tuple[str, int]] = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
    5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8),
    12: ("<d", 8),
}
GGUF_ARRAY = 9
GGUF_STRING = 8


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _note(errors: dict[str, str], field: str, exc: object) -> None:
    """Record why a probe returned null, without ever raising."""
    try:
        errors[field] = f"{type(exc).__name__}: {exc}"
    except Exception:  # noqa: BLE001 - an error report must not itself fail
        errors[field] = "probe failed"


def _run(cmd: list[str], timeout: float = SUBPROCESS_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _json_from(text: str) -> Any:
    """Pull the JSON object out of a tool's stdout.

    rocm-smi exits non-zero and may print a banner around the document, so the
    return code is not evidence of anything and the JSON is located by brace.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in output")
    return json.loads(text[start : end + 1])


def _num(text: Any) -> float | None:
    """First number in a rocm-smi value: '(243Mhz)' -> 243.0, 'auto' -> None."""
    if text is None:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(text))
    return float(match.group()) if match else None


def _num_column(value: Any, _label: str = "") -> float | None:
    return _num(value)


def _text_column(value: Any, _label: str = "") -> str | None:
    return str(value).strip() or None


def _mb_from_label(value: Any, label: str) -> float | None:
    """Bytes to MB, trusting the unit the header advertises rather than a guess."""
    if value is None or not str(value).strip().isdigit():
        return None
    raw = int(str(value).strip())
    lowered = label.lower()
    if "(b)" in lowered:
        return round(raw / 1024 / 1024, 1)
    if "mb" in lowered:
        return float(raw)
    raise ValueError(f"unrecognised unit in rocm-smi column {label!r}")


# --------------------------------------------------------------------------
# file hashing
# --------------------------------------------------------------------------


def _load_cache() -> dict[str, Any]:
    try:
        data = json.loads(CACHE_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - a missing or corrupt cache is not an error
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_name(CACHE_PATH.name + ".tmp")
        tmp.write_text(json.dumps(cache, indent=1, sort_keys=True))
        tmp.replace(CACHE_PATH)
    except Exception:  # noqa: BLE001 - the cache is an optimisation, not a record
        pass


def sha256_file(path: str | os.PathLike[str], cache: bool = True) -> str:
    """sha256 of a file, memoised by (size, mtime_ns) so a sweep hashes once."""
    target = Path(path)
    stat = target.stat()
    key = str(target)
    if cache:
        entry = _load_cache().get(key)
        if (
            isinstance(entry, dict)
            and entry.get("size") == stat.st_size
            and entry.get("mtime_ns") == stat.st_mtime_ns
            and isinstance(entry.get("sha256"), str)
        ):
            return entry["sha256"]
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
            digest.update(chunk)
    if cache:
        store = _load_cache()
        store[key] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": digest.hexdigest(),
        }
        _save_cache(store)
    return digest.hexdigest()


def _hash_or_none(errors: dict[str, str], field: str, path: Path) -> str | None:
    try:
        return sha256_file(path)
    except Exception as exc:  # noqa: BLE001
        _note(errors, field, exc)
        return None


# --------------------------------------------------------------------------
# binary identity
# --------------------------------------------------------------------------


def binary_identity(binary: str | None, errors: dict[str, str]) -> dict[str, Any]:
    """Executable hash, resolved path, version, and the shared objects beside it.

    The libraries are the measurement: the launcher stub at 17 KB cannot differ
    between a gfx1201-only and a fat multi-arch build, `libggml-hip.so` can and
    does. Symlinks are resolved and de-duplicated, so `libggml.so`,
    `libggml.so.0` and `libggml.so.0.21.0` contribute one hash under the first
    name that sorts.
    """
    out: dict[str, Any] = {
        "path": None, "sha256": None, "size": None, "version": None,
        "libs": [], "libs_sha256": None, "lib_dir": None,
    }
    if not binary:
        errors["binary"] = "no binary given"
        return out

    target = Path(binary).expanduser()
    out["path"] = str(target.resolve())
    if target.is_file():
        out["size"] = target.stat().st_size
        out["sha256"] = _hash_or_none(errors, "binary.sha256", target)
        try:
            done = _run([out["path"], "--version"], timeout=VERSION_TIMEOUT)
            version = (done.stdout + done.stderr).strip()
            out["version"] = version[:4000] or None
        except Exception as exc:  # noqa: BLE001 - a bad --version is not fatal
            _note(errors, "binary.version", exc)
    else:
        errors["binary.path"] = f"not a file: {out['path']}"

    lib_dir = target.resolve().parent
    out["lib_dir"] = str(lib_dir)
    seen: dict[Path, str] = {}
    libs: list[dict[str, Any]] = []
    for pattern in LIB_GLOBS:
        for entry in sorted(lib_dir.glob(pattern)):
            try:
                real = entry.resolve()
            except OSError as exc:
                _note(errors, f"binary.libs.{entry.name}", exc)
                continue
            if real in seen:
                continue
            seen[real] = entry.name
            record = {"name": entry.name, "path": str(real), "size": None, "sha256": None}
            try:
                record["size"] = real.stat().st_size
            except OSError as exc:
                _note(errors, f"binary.libs.{entry.name}", exc)
            record["sha256"] = _hash_or_none(errors, f"binary.libs.{entry.name}", real)
            libs.append(record)
    out["libs"] = libs
    if libs:
        digest = hashlib.sha256()
        for record in libs:
            digest.update(f"{record['name']}:{record['sha256']}\n".encode())
        out["libs_sha256"] = digest.hexdigest()
    else:
        errors["binary.libs"] = f"no {'/'.join(LIB_GLOBS)} beside {lib_dir}"
    return out


# --------------------------------------------------------------------------
# build recipe
# --------------------------------------------------------------------------


def _flags_from_cmake_cache(cache_path: Path) -> list[str]:
    flags: set[str] = set()
    for line in cache_path.read_text(errors="replace").splitlines():
        if ":" not in line or "=" not in line or line.startswith(("//", "#")):
            continue
        name, _, value = line.partition("=")
        name = name.split(":", 1)[0]
        # cmake writes "KEY-ADVANCED:INTERNAL=1" markers next to the real entry.
        if name.endswith("-ADVANCED"):
            continue
        if name.startswith(RECIPE_KEY_PREFIXES):
            flags.add(f"{name}={value}")
    return sorted(flags)


def _flags_from_build_script(script: Path) -> list[str]:
    text = script.read_text(errors="replace")
    found = re.findall(r"-D[A-Za-z_][A-Za-z0-9_]*(?:=[^\s\\\"']+)?", text)
    return sorted(set(found))


def build_recipe(binary: str | None, errors: dict[str, str]) -> dict[str, Any]:
    """Hash of the cmake flags this binary was built with.

    Preferred source is the CMakeCache.txt of the build tree containing the
    binary, because that is the configuration that actually produced it. The
    script is the fallback, and its own hash is always recorded so a recipe
    change is visible even when the flags are not.
    """
    out: dict[str, Any] = {
        "source": None, "recipe_hash": None, "flags": [],
        "script": str(BUILD_SCRIPT), "script_sha256": None, "cmake_cache": None,
    }
    if BUILD_SCRIPT.is_file():
        out["script_sha256"] = _hash_or_none(errors, "build_recipe.script_sha256", BUILD_SCRIPT)
    else:
        errors["build_recipe.script"] = f"missing {BUILD_SCRIPT}"

    binary_dir = Path(binary).expanduser().resolve().parent if binary else None
    flags: list[str] = []
    for candidate in BUILD_DIR_CANDIDATES:
        if candidate is None:
            continue
        cache = candidate / "CMakeCache.txt"
        if not cache.is_file():
            continue
        try:
            contained = binary_dir is not None and binary_dir.is_relative_to(candidate.resolve())
        except OSError:
            contained = False
        if not contained:
            continue
        try:
            flags = _flags_from_cmake_cache(cache)
        except Exception as exc:  # noqa: BLE001
            _note(errors, "build_recipe.cmake_cache", exc)
            continue
        out["cmake_cache"] = str(cache)
        out["source"] = "cmake_cache"
        break

    if not flags:
        if not BUILD_SCRIPT.is_file():
            errors["build_recipe"] = "no build tree and no build script to read"
            return out
        try:
            flags = _flags_from_build_script(BUILD_SCRIPT)
        except Exception as exc:  # noqa: BLE001
            _note(errors, "build_recipe", exc)
            return out
        out["source"] = "build_prism.sh"

    out["flags"] = flags
    if not flags:
        # A hash of the empty string would compare equal to every other empty
        # recipe, which is worse than admitting the recipe is unknown.
        errors["build_recipe.flags"] = f"no -D flags found in {out['source']}"
        return out
    out["recipe_hash"] = hashlib.sha256("\n".join(flags).encode()).hexdigest()
    return out


# --------------------------------------------------------------------------
# model identity
# --------------------------------------------------------------------------


def _skip_gguf_value(handle: Any, vtype: int) -> Any:
    """Consume one GGUF value; arrays are seeked past, never materialised."""
    if vtype in GGUF_FIXED:
        return struct.unpack(GGUF_FIXED[vtype][0], handle.read(GGUF_FIXED[vtype][1]))[0]
    if vtype == GGUF_STRING:
        (length,) = struct.unpack("<Q", handle.read(8))
        return handle.read(length).decode("utf-8", "replace")
    if vtype == GGUF_ARRAY:
        (elem_type,) = struct.unpack("<I", handle.read(4))
        (count,) = struct.unpack("<Q", handle.read(8))
        if elem_type in GGUF_FIXED:
            handle.seek(GGUF_FIXED[elem_type][1] * count, 1)
        elif elem_type == GGUF_STRING:
            for _ in range(count):
                (length,) = struct.unpack("<Q", handle.read(8))
                handle.seek(length, 1)
        else:
            raise ValueError(f"unknown GGUF array element type {elem_type}")
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the GGUF header only: architecture, context length, file type.

    Byte-level and dependency-free. The whole key table is walked (the tokenizer
    arrays are seeked past, so a 248k-entry vocabulary costs nothing), which
    matters because `general.file_type` can sit after them.
    """
    info: dict[str, Any] = {"version": None, "tensor_count": None, "kv_count": None,
                            "truncated": False, "keys": {}}
    with open(path, "rb") as handle:
        magic = handle.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file (magic {magic!r})")
        (version,) = struct.unpack("<I", handle.read(4))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        tensor_count, kv_count = struct.unpack("<QQ", handle.read(16))
        info["version"] = version
        info["tensor_count"] = tensor_count
        info["kv_count"] = kv_count

        for index in range(kv_count):
            if handle.tell() > MAX_GGUF_BYTES or index >= MAX_GGUF_KEYS:
                info["truncated"] = True
                break
            (key_len,) = struct.unpack("<Q", handle.read(8))
            key = handle.read(key_len).decode("utf-8", "replace")
            (vtype,) = struct.unpack("<I", handle.read(4))
            value = _skip_gguf_value(handle, vtype)
            if value is not None and isinstance(value, str):
                value = value[:MAX_STRING_CHARS]
            if value is not None and isinstance(value, float) and not math.isfinite(value):
                value = None
            if value is not None:
                info["keys"][key] = value

    keys = info["keys"]
    arch = keys.get("general.architecture")
    info["architecture"] = arch
    info["n_ctx_train"] = keys.get(f"{arch}.context_length") if arch else None
    if info["n_ctx_train"] is None:
        info["n_ctx_train"] = keys.get("general.context_length")
    info["block_count"] = keys.get(f"{arch}.block_count") if arch else None
    info["file_type"] = keys.get("general.file_type")
    info["file_type_name"] = GGUF_FILE_TYPES.get(info["file_type"]) if isinstance(
        info["file_type"], int
    ) else None
    info["name"] = keys.get("general.name")
    info["size_label"] = keys.get("general.size_label")
    info["metadata"] = {
        key: value for key, value in keys.items() if key in GGUF_KEYS
        or key.split(".", 1)[-1] in GGUF_ARCH_SUFFIXES
    }
    return info


def model_identity(model: str | None, errors: dict[str, str]) -> dict[str, Any]:
    """sha256, size and GGUF header facts for one model pack."""
    out: dict[str, Any] = {
        "path": None, "sha256": None, "size": None, "mtime": None, "gguf": None,
    }
    if not model:
        errors["model"] = "no model given"
        return out
    target = Path(model).expanduser()
    out["path"] = str(target.resolve())
    if not target.is_file():
        errors["model.path"] = f"not a file: {out['path']}"
        return out
    stat = target.stat()
    out["size"] = stat.st_size
    out["mtime"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(stat.st_mtime))
    out["sha256"] = _hash_or_none(errors, "model.sha256", target)
    try:
        out["gguf"] = read_gguf_metadata(target)
    except Exception as exc:  # noqa: BLE001 - a non-GGUF pack is a recordable fact
        _note(errors, "model.gguf", exc)
    gguf = out["gguf"]
    if isinstance(gguf, dict):
        if gguf.get("file_type") is not None and gguf.get("file_type_name") is None:
            errors["model.gguf.file_type_name"] = (
                f"general.file_type {gguf['file_type']} is outside the GGML enum "
                f"(known 0-40): fork-specific, name not guessed from the filename"
            )
        if gguf.get("truncated"):
            errors["model.gguf.truncated"] = (
                f"stopped after {MAX_GGUF_KEYS} keys / {MAX_GGUF_BYTES} bytes"
            )
    return out


# --------------------------------------------------------------------------
# host and runtime
# --------------------------------------------------------------------------


def _cpu_info(errors: dict[str, str]) -> tuple[str | None, float | None]:
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
        model = next(
            (line.split(":", 1)[1].strip()
             for line in text.splitlines() if line.startswith("model name")),
            None,
        )
        cores = next(
            (_num(line.split(":", 1)[1]) for line in text.splitlines()
             if line.startswith("cpu cores")),
            None,
        )
        return model, cores
    except Exception as exc:  # noqa: BLE001
        _note(errors, "host.cpu", exc)
        return None, None


def _card_info(device: int, errors: dict[str, str], field: str = "runtime.gpu") -> dict[str, Any]:
    """Card series and gfx target, straight from the driver via rocm-smi."""
    out: dict[str, Any] = {"gpu": None, "gfx_target": None, "card": f"card{device}"}
    try:
        done = _run(["rocm-smi", "--showproductname", "--json"])
        card = _json_from(done.stdout).get(out["card"])
        if not isinstance(card, dict):
            raise ValueError(f"{out['card']} missing from rocm-smi --showproductname")
        out["gpu"] = card.get("Card Series")
        out["gfx_target"] = card.get("GFX Version")
    except Exception as exc:  # noqa: BLE001 - e.g. rocm-smi absent
        _note(errors, field, exc)
    return out


def host_info(errors: dict[str, str], device: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {
        "cpu": None, "cpu_cores": None, "cpu_threads": os.cpu_count(),
        "gpu": None, "gfx_target": None, "os": None, "kernel_release": None,
        "machine": None,
    }
    cpu, cores = _cpu_info(errors)
    out["cpu"], out["cpu_cores"] = cpu, cores
    try:
        out["kernel_release"] = platform.release()
    except Exception as exc:  # noqa: BLE001
        _note(errors, "host.kernel_release", exc)
    try:
        out["machine"] = platform.machine()
    except Exception as exc:  # noqa: BLE001
        _note(errors, "host.machine", exc)
    try:
        text = Path("/etc/os-release").read_text(errors="replace")
        match = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', text, re.MULTILINE)
        out["os"] = match.group(1) if match else None
    except Exception as exc:  # noqa: BLE001
        _note(errors, "host.os", exc)
    card = _card_info(device, errors, field="host.gpu")
    out["gpu"], out["gfx_target"] = card["gpu"], card["gfx_target"]
    return out


def runtime_info(errors: dict[str, str]) -> dict[str, Any]:
    """ROCm and the amdgpu module: what the kernels were compiled and loaded by."""
    out: dict[str, Any] = {
        "rocm_path": None, "rocm_version": None, "hip_version": None,
        "amdgpu_module": None, "amdgpu_vermagic": None,
        "amdgpu_module_sha256": None, "amdgpu_version": None,
    }
    try:
        candidate = os.environ.get("ROCM_PATH") or "/opt/rocm"
        rocm = Path(candidate)
        if not rocm.exists():
            raise FileNotFoundError(f"no ROCm at {candidate} and ROCM_PATH unset")
        out["rocm_path"] = str(rocm.resolve())
        version_file = rocm / ".info" / "version"
        if version_file.is_file():
            out["rocm_version"] = version_file.read_text(errors="replace").strip() or None
        else:
            raise FileNotFoundError(f"no {version_file}")
        if out["rocm_path"] != str(rocm):
            errors["runtime.rocm_path"] = f"{candidate} resolves to {out['rocm_path']}"
    except Exception as exc:  # noqa: BLE001
        _note(errors, "runtime.rocm_version", exc)

    try:
        done = _run(["hipconfig", "--version"])
        out["hip_version"] = (done.stdout + done.stderr).strip().splitlines()[0] or None
    except Exception as exc:  # noqa: BLE001 - hipconfig is not always installed
        _note(errors, "runtime.hip_version", exc)

    # The amdgpu driver is in-tree on this distro: it carries no version string,
    # so the module file's own hash plus its vermagic is the identity available.
    try:
        filename = _run(["modinfo", "-F", "filename", "amdgpu"]).stdout.strip()
        if not filename:
            raise ValueError("modinfo returned no filename for amdgpu")
        out["amdgpu_module"] = filename
        vermagic = _run(["modinfo", "-F", "vermagic", "amdgpu"]).stdout.strip()
        out["amdgpu_vermagic"] = vermagic or None
        module = Path(filename)
        if module.is_file() and module.stat().st_size < 256 * 1024 * 1024:
            out["amdgpu_module_sha256"] = _hash_or_none(
                errors, "runtime.amdgpu_module_sha256", module
            )
        errors["runtime.amdgpu_version"] = (
            "in-tree amdgpu exposes no version (modinfo has no version field); "
            "kernel release + module sha256 identify it instead"
        )
    except Exception as exc:  # noqa: BLE001
        _note(errors, "runtime.amdgpu_module", exc)
    return out


# --------------------------------------------------------------------------
# machine state
# --------------------------------------------------------------------------

_STATE_FLAGS = (
    "rocm-smi", "--showmeminfo", "vram", "--showtemp", "--showclocks",
    "--showperflevel", "--json",
)


def _gpu_pids(errors: dict[str, str], field: str) -> list[dict[str, Any]]:
    """Processes holding a GPU, per rocm-smi's KFD table.

    Value shape is "name, gpu, vram_bytes, sdma_bytes, cu_occupancy".
    """
    out: list[dict[str, Any]] = []
    try:
        done = _run(["rocm-smi", "--showpids", "--json"])
        system = _json_from(done.stdout).get("system") or {}
        for key, value in sorted(system.items()):
            parts = [part.strip() for part in str(value).split(",")]
            pid = int(key[3:]) if key.upper().startswith("PID") and key[3:].isdigit() else None
            out.append(
                {
                    "pid": pid,
                    "name": parts[0] or None,
                    "gpu": parts[1] if len(parts) > 1 else None,
                    "vram_bytes": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
                }
            )
    except Exception as exc:  # noqa: BLE001
        _note(errors, field, exc)
    return out


def machine_state(
    device: int = 0, errors: dict[str, str] | None = None, prefix: str = "machine_state"
) -> dict[str, Any]:
    """Volatile GPU state: VRAM, the pids holding it, temperature, clocks, perf.

    Every field is independently nullable; a rocm-smi that is missing, wedged or
    printing a banner records nulls and a reason and returns a usable dict.
    """
    errors = {} if errors is None else errors
    out: dict[str, Any] = {
        "at": _iso(), "device": device, "card": f"card{device}",
        "gpu": None, "gfx_target": None,
        "vram_used_mb": None, "vram_total_mb": None,
        "temp_edge_c": None, "temp_junction_c": None, "temp_memory_c": None,
        "sclk_mhz": None, "sclk_level": None, "mclk_mhz": None,
        "perf_level": None, "gpu_pids": [], "n_gpu_pids": 0,
    }
    card = _card_info(device, errors, field=f"{prefix}.gpu")
    out["gpu"], out["gfx_target"] = card["gpu"], card["gfx_target"]

    try:
        done = _run(list(_STATE_FLAGS))
        card_state = _json_from(done.stdout).get(out["card"])
        if not isinstance(card_state, dict):
            raise ValueError(f"{out['card']} missing from rocm-smi output")

        def take(field: str, fragment: str, convert: Callable[[Any, str], Any],
                 exclude: str = "") -> None:
            """One column, one field: a bad column nulls only itself."""
            try:
                for key, value in card_state.items():
                    lowered = key.lower()
                    if fragment.lower() in lowered and (
                        not exclude or exclude.lower() not in lowered
                    ):
                        out[field] = convert(value, key)
                        return
                raise KeyError(f"no rocm-smi column matching {fragment!r}")
            except Exception as exc:  # noqa: BLE001
                _note(errors, f"{prefix}.{field}", exc)

        take("vram_used_mb", "Total Used Memory", _mb_from_label)
        take("vram_total_mb", "Total Memory", _mb_from_label, exclude="used")
        take("temp_edge_c", "Sensor edge", _num_column)
        take("temp_junction_c", "Sensor junction", _num_column)
        take("temp_memory_c", "Sensor memory", _num_column)
        take("sclk_mhz", "sclk clock speed", _num_column)
        take("sclk_level", "sclk clock level", _text_column)
        take("mclk_mhz", "mclk clock speed", _num_column)
        take("perf_level", "Performance Level", _text_column)
    except Exception as exc:  # noqa: BLE001 - a dead rocm-smi nulls the whole state
        _note(errors, prefix, exc)

    out["gpu_pids"] = _gpu_pids(errors, f"{prefix}.gpu_pids")
    out["n_gpu_pids"] = len(out["gpu_pids"])
    return out


# --------------------------------------------------------------------------
# the record
# --------------------------------------------------------------------------


def collect(
    binary: str | None = None, model: str | None = None, device: int = 0
) -> dict[str, Any]:
    """The whole environment record. Never raises; nulls and reasons instead."""
    errors: dict[str, str] = {}
    record: dict[str, Any] = {"captured": _iso(), "errors": errors}
    sections: list[tuple[str, Callable[[], Any]]] = [
        ("binary", lambda: binary_identity(binary, errors)),
        ("build_recipe", lambda: build_recipe(binary, errors)),
        ("model", lambda: model_identity(model, errors)),
        ("host", lambda: host_info(errors, device)),
        ("runtime", lambda: runtime_info(errors)),
    ]
    for name, probe in sections:
        try:
            record[name] = probe()
        except Exception as exc:  # noqa: BLE001 - a section must not kill the run
            record[name] = None
            _note(errors, name, exc)
    try:
        record["machine_state"] = {
            "before": machine_state(device, errors, "machine_state.before"),
            "after": None,
        }
    except Exception as exc:  # noqa: BLE001
        record["machine_state"] = {"before": None, "after": None}
        _note(errors, "machine_state.before", exc)
    return record


def close_machine_state(record: dict[str, Any], device: int = 0) -> dict[str, Any]:
    """Fill in the `after` half of the machine state. Call once the sweep ends."""
    if not isinstance(record, dict):
        return record
    try:
        errors = record.setdefault("errors", {})
        state = record.setdefault("machine_state", {"before": None, "after": None})
        state["after"] = machine_state(device, errors, "machine_state.after")
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never fail a run
        _note(record.setdefault("errors", {}), "machine_state.after", exc)
    return record


def host_block(record: dict[str, Any] | None) -> dict[str, Any]:
    """The compact `host` block, probed, for readers of the old JSON shape."""
    host = (record or {}).get("host") or {}
    return {
        "cpu": host.get("cpu"),
        "gpu": host.get("gpu"),
        "gfx_target": host.get("gfx_target"),
        "os": host.get("os"),
        "kernel_release": host.get("kernel_release"),
    }
