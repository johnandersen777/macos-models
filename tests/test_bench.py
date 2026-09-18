"""Unit tests for the throughput harness.

These run without a model or a GPU: the HTTP client is faked, and the only
subprocess touched (rocm-smi) is monkeypatched. The end-to-end tests that do
need the real server live in test_model_e2e.py and skip when it is absent.

    python3 -m pytest tests/ -v
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import bench as bench_mod  # noqa: E402
import configs as cfg  # noqa: E402
from llamacpp import Client, Server, Timings, vram_used_mb  # noqa: E402


class FakeClient(Client):
    """A Client whose tokenizer is whitespace-based.

    build_prompt only ever calls tokenize/detokenize, so this is enough to
    exercise the token-count arithmetic without a server.
    """

    def __init__(self) -> None:  # noqa: D107 - deliberately not calling super
        self.calls: list[str] = []

    def tokenize(self, content: str) -> list[int]:
        self.calls.append("tokenize")
        return list(range(len(content.split())))

    def detokenize(self, tokens: list[int]) -> str:
        self.calls.append("detokenize")
        return " ".join(f"w{i}" for i in tokens)


class TestBuildPrompt:
    def test_prompt_ends_with_instruction(self) -> None:
        client = FakeClient()
        prompt, actual = bench_mod.build_prompt(client, 100)
        assert prompt.endswith(bench_mod.PROMPT_SUFFIX)
        assert actual >= 90, "should land close to the target token count"

    def test_zero_target_is_just_the_suffix(self) -> None:
        client = FakeClient()
        prompt, actual = bench_mod.build_prompt(client, 0)
        assert prompt == bench_mod.PROMPT_SUFFIX
        assert actual > 0, "even the smallest prompt must be non-empty"

    def test_target_smaller_than_suffix_still_returns_suffix(self) -> None:
        client = FakeClient()
        prompt, _ = bench_mod.build_prompt(client, 2)
        assert prompt == bench_mod.PROMPT_SUFFIX

    def test_large_target_is_bounded_by_a_constant_number_of_tokenizer_calls(
        self,
    ) -> None:
        # build_prompt must not tokenize the filler once per repetition; that
        # would make a 262144-token prompt pathologically slow.
        client = FakeClient()
        bench_mod.build_prompt(client, 50_000)
        assert len(client.calls) <= 6


class TestTimings:
    def test_parses_a_full_timings_block(self) -> None:
        body = {
            "timings": {
                "prompt_n": 512,
                "prompt_ms": 500.0,
                "prompt_per_second": 1024.0,
                "predicted_n": 128,
                "predicted_ms": 2560.0,
                "predicted_per_second": 50.0,
                "cache_n": 0,
            }
        }
        t = Timings.from_response(body, wall_ms=3200.0)
        assert t.prompt_n == 512
        assert t.predicted_per_second == 50.0
        assert t.wall_ms == 3200.0

    def test_missing_timings_degrades_to_zero(self) -> None:
        t = Timings.from_response({}, wall_ms=10.0)
        assert t.predicted_n == 0
        assert t.prompt_per_second == 0.0

    def test_as_dict_rounds_floats(self) -> None:
        t = Timings(prompt_per_second=1.23456, predicted_per_second=7.89012)
        d = t.as_dict()
        assert d["prompt_per_second"] == 1.23
        assert d["predicted_per_second"] == 7.89


class TestServerCommand:
    def test_command_carries_model_port_and_flags(self) -> None:
        server = Server(
            binary="/bin/llama-server",
            model="/models/m.gguf",
            flags=["-fa", "on", "-c", "262144"],
            port=1234,
        )
        cmd = server.command
        assert cmd[0] == "/bin/llama-server"
        assert "--model" in cmd and "/models/m.gguf" in cmd
        assert "--port" in cmd and "1234" in cmd
        # Flags must survive intact and in order.
        assert cmd[-4:] == ["-fa", "on", "-c", "262144"]

    def test_host_is_loopback(self) -> None:
        server = Server(binary="/bin/x", model="/m.gguf", flags=[], port=9)
        assert "127.0.0.1" in server.command


class TestVramParsing:
    def test_parses_rocm_smi_csv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        csv = (
            "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
            "card0,17095983104,14807162880\n"
            "card1,536870912,21233664\n"
        )
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 0, csv, ""),
        )
        # 14807162880 B == 14121.06 MiB, rounded to 1 decimal place.
        assert vram_used_mb(device=0) == pytest.approx(14807162880 / 1024 / 1024, abs=0.05)

    def test_returns_none_when_rocm_smi_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise FileNotFoundError("rocm-smi")

        monkeypatch.setattr(subprocess, "run", boom)
        assert vram_used_mb() is None


class TestConfigResolution:
    def test_every_config_is_a_flag_list(self) -> None:
        for name in cfg.CONFIGS:
            flags = cfg.resolve(name)
            assert isinstance(flags, list)
            assert all(isinstance(f, str) for f in flags)

    def test_unknown_config_exits_with_helpful_message(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cfg.resolve("nope")
        assert "unknown config" in str(excinfo.value)

    def test_flash_attention_is_never_disabled(self) -> None:
        # The ternary kernels require -fa; a config that turned it off would
        # silently produce garbage or fail to load.
        for name in cfg.CONFIGS:
            flags = cfg.resolve(name)
            if "-fa" in flags:
                assert flags[flags.index("-fa") + 1] == "on", name


class TestTimeBudget:
    """The guard that stops an unattended sweep wandering into a long run."""

    def test_estimate_grows_with_prompt_size(self) -> None:
        assert bench_mod.estimate_seconds(262144, 128) > bench_mod.estimate_seconds(8192, 128)

    def test_a_full_context_prefill_is_estimated_in_minutes(self) -> None:
        # If this ever estimates as cheap, the guard has stopped protecting
        # anything and a 262144-token prefill would run unannounced.
        assert bench_mod.estimate_seconds(262144, 128) > 600

    def test_a_small_prompt_is_estimated_as_quick(self) -> None:
        assert bench_mod.estimate_seconds(8192, 128) < 60

    def test_estimate_accounts_for_the_decode_leg(self) -> None:
        assert bench_mod.estimate_seconds(0, 2048) > bench_mod.estimate_seconds(0, 64)


class TestArgParsing:
    def test_parse_int_list(self) -> None:
        assert bench_mod.parse_int_list("0,8192, 262144") == [0, 8192, 262144]

    def test_parse_int_list_rejects_junk(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError):
            bench_mod.parse_int_list("0,abc")


class TestWriteOutputs:
    def test_writes_json_csv_and_markdown(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(bench_mod, "RESULTS_DIR", tmp_path)
        run = bench_mod.RunResult(
            config="kv4",
            flags=["-fa", "on"],
            ctx=262144,
            binary="/bin/llama-server",
            model="/m.gguf",
            n_ctx_reported=262144,
            load_seconds=2.0,
            vram_mb_after_load=14121.1,
        )
        run.measurements.append(
            bench_mod.Measurement(
                config="kv4",
                ctx=262144,
                target_prompt_tokens=8192,
                actual_prompt_tokens=8182,
                n_predict=128,
                reps=2,
                pp_tokens_per_second=864.9,
                tg_tokens_per_second=47.3,
                ok=True,
            )
        )

        bench_mod.write_outputs([run], "test-stamp")

        data = json.loads((tmp_path / "run-test-stamp.json").read_text())
        assert data["runs"][0]["config"] == "kv4"
        assert data["runs"][0]["measurements"][0]["tg_tokens_per_second"] == 47.3

        csv_text = (tmp_path / "run-test-stamp.csv").read_text()
        assert "kv4" in csv_text and "864.9" in csv_text

        md_text = (tmp_path / "run-test-stamp.md").read_text()
        assert "| kv4 | 262144 |" in md_text

    def test_records_a_failed_server_as_a_row(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # A config that OOMs must still appear in the output, not vanish.
        monkeypatch.setattr(bench_mod, "RESULTS_DIR", tmp_path)
        run = bench_mod.RunResult(
            config="kv8",
            flags=[],
            ctx=262144,
            binary="/bin/llama-server",
            model="/m.gguf",
            server_error="llama-server exited with code 1",
        )
        bench_mod.write_outputs([run], "fail-stamp")
        csv_text = (tmp_path / "run-fail-stamp.csv").read_text()
        assert "kv8" in csv_text
        assert "exited with code 1" in csv_text
