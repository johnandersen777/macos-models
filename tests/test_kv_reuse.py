"""KV slot save/restore across server restarts, without a server.

The reuse path is pure bookkeeping: which rep reuses the cache, when the slot
is saved, and what PP means once nothing was prefilled. A fake Client records
that bookkeeping so it can be asserted without a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import bench as bench_mod  # noqa: E402
from llamacpp import Client, Timings, kv_tag  # noqa: E402


class RecordingClient(Client):
    """A Client that records calls and returns canned timings.

    `tokenize`/`detokenize` are whitespace-based, which is all build_prompt
    needs. Every other method is replaced, so no HTTP is ever attempted.
    """

    def __init__(self, n_predict: int = 8, cache_hit: bool = True) -> None:  # noqa: D107 - no super
        self.n_predict = n_predict
        # cache_hit=False reproduces this fork build: the request asks for the
        # cache, the server reports cache_n=0 and re-prefills the whole prompt.
        self.cache_hit = cache_hit
        self.events: list[tuple[str, object]] = []

    def tokenize(self, content: str) -> list[int]:
        return list(range(len(content.split())))

    def detokenize(self, tokens: list[int]) -> str:
        return " ".join(f"w{i}" for i in tokens)

    def completion(self, prompt, n_predict=128, cache_prompt=False, **_kw):
        self.events.append(("completion", cache_prompt))
        served = cache_prompt and self.cache_hit
        timings = Timings(
            prompt_n=1 if served else 100,
            prompt_ms=10.0,
            prompt_per_second=10.0,
            predicted_n=self.n_predict,
            predicted_ms=1.0,
            predicted_per_second=42.0,
            cache_n=100 if served else 0,
        )
        return {}, timings

    def slot_save(self, filename, slot_id=0):
        self.events.append(("save", filename))
        return {"n_saved": 1}

    def slot_restore(self, filename, slot_id=0):
        self.events.append(("restore", filename))
        return {"n_restored": 1}


class TestKvTag:
    def test_default_is_f16(self) -> None:
        assert kv_tag(["-ngl", "99", "-fa", "on"]) == "k-f16_v-f16"

    def test_q4(self) -> None:
        flags = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        assert kv_tag(flags) == "k-q4_0_v-q4_0"

    def test_distinct_types_get_distinct_tags(self) -> None:
        q4 = kv_tag(["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"])
        q8 = kv_tag(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
        asym = kv_tag(["--cache-type-k", "q4_0", "--cache-type-v", "q8_0"])
        assert len({q4, q8, asym}) == 3

    def test_stable_and_filename_safe(self) -> None:
        flags = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        tag = kv_tag(flags)
        assert tag == kv_tag(list(flags))  # deterministic
        assert not (set(tag) & set("/\\ :"))  # fs_validate_filename rejects these
        assert kv_tag(["--cache-type-k"]) == "k-f16_v-f16"  # dangling flag


class TestSlotFilename:
    def test_deterministic(self) -> None:
        flags = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        assert bench_mod.slot_filename(flags, 262144, 32768) == (
            bench_mod.slot_filename(list(flags), 262144, 32768)
        )

    def test_distinguishes_kv_type_and_prompt_size(self) -> None:
        q4 = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        names = {
            bench_mod.slot_filename(q4, 262144, 32768),
            bench_mod.slot_filename(q8, 262144, 32768),
            bench_mod.slot_filename(q4, 262144, 8192),
            bench_mod.slot_filename(q4, 131072, 32768),
        }
        assert len(names) == 4

    def test_batch_flags_do_not_change_the_key(self) -> None:
        base = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
        with_ub = [*base, "-ub", "128", "-b", "512"]
        assert bench_mod.slot_filename(base, 262144, 32768) == bench_mod.slot_filename(
            with_ub, 262144, 32768
        )


class TestMeasurePointDefault:
    """No --reuse-kv means byte-identical behaviour: every rep prefills."""

    def test_all_reps_prefill_and_no_slot_is_touched(self, tmp_path: Path) -> None:
        client = RecordingClient()
        point = bench_mod.measure_point(client, "kv4", 262144, 16, 8, 3)
        assert point.ok
        assert [e for e in client.events if e[0] == "completion"] == [
            ("completion", False),
            ("completion", False),
            ("completion", False),
        ]
        assert not any(e[0] in ("save", "restore") for e in client.events)
        assert point.primed is False
        assert point.pp_tokens_per_second == 10.0


class TestMeasurePointPrime:
    """No saved slot: rep 0 prefills, saves, then reps reuse the cache."""

    def test_rep0_prefills_saves_then_reps_reuse(self, tmp_path: Path) -> None:
        slot = bench_mod.slot_filename([], 262144, 16)
        client = RecordingClient()
        point = bench_mod.measure_point(
            client, "kv4", 262144, 16, 8, 3, reuse_dir=tmp_path, slot_file=slot
        )
        assert point.ok
        assert point.primed is False
        # save must land after rep 0's prefill and before rep 1, so the persisted
        # state is the clean prompt KV, not prompt + generated tokens.
        assert client.events == [
            ("completion", False),
            ("save", slot),
            ("completion", True),
            ("completion", True),
        ]
        assert point.pp_tokens_per_second == 10.0  # PP from rep 0 only
        assert point.n_reps == 3
        assert point.slot_file == slot


class TestMeasurePointRestore:
    """A saved slot exists: restore, then every rep reuses the cache."""

    def test_restore_then_all_reps_reuse(self, tmp_path: Path) -> None:
        slot = bench_mod.slot_filename([], 262144, 16)
        (tmp_path / slot).write_bytes(b"fake slot")
        client = RecordingClient()
        point = bench_mod.measure_point(
            client, "kv4", 262144, 16, 8, 3, reuse_dir=tmp_path, slot_file=slot
        )
        assert point.ok
        assert point.primed is True
        assert point.pp_tokens_per_second == 0.0
        assert point.pp_ms == 0.0
        assert client.events == [
            ("restore", slot),
            ("completion", True),
            ("completion", True),
            ("completion", True),
        ]

    def test_short_decodes_are_counted_not_dropped(self, tmp_path: Path) -> None:
        slot = bench_mod.slot_filename([], 262144, 16)
        (tmp_path / slot).write_bytes(b"fake slot")
        client = RecordingClient(n_predict=4)  # EOS before the 8-token budget
        point = bench_mod.measure_point(
            client, "kv4", 262144, 16, 8, 2, reuse_dir=tmp_path, slot_file=slot
        )
        assert point.ok
        assert point.short_decodes == 2
        assert point.n_reps == 2


class TestMeasurePointRestoreNoOp:
    """A slot file exists but the restore does not take -- this fork build.

    The following completion still re-prefills the whole prompt, so PP must be
    a real number and the point must not claim it was primed. Reporting PP=0
    here would hide a prefill that was actually paid, which is the failure mode
    this whole guard exists to prevent.
    """

    def test_restore_miss_falls_back_to_real_prefill(self, tmp_path: Path) -> None:
        slot = bench_mod.slot_filename([], 262144, 16)
        (tmp_path / slot).write_bytes(b"fake slot")
        client = RecordingClient(cache_hit=False)
        point = bench_mod.measure_point(
            client, "kv4", 262144, 16, 8, 3, reuse_dir=tmp_path, slot_file=slot
        )
        assert point.ok
        assert point.restore_attempted is True
        assert point.restore_failed is True
        assert point.primed is False
        assert point.pp_tokens_per_second == 10.0  # real PP from the missed rep
        assert point.pp_ms == 10.0
        # restore, rep 0's (missed) cache attempt, the save, then in-memory reuse
        assert client.events == [
            ("restore", slot),
            ("completion", True),
            ("save", slot),
            ("completion", True),
            ("completion", True),
        ]
        assert point.n_reps == 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
