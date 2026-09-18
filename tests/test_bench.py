"""Unit tests for the throughput harness.

These run without a model or a GPU: the HTTP client is faked, and the only
subprocess touched (rocm-smi) is monkeypatched. The end-to-end tests that do
need the real server live in test_model_e2e.py and skip when it is absent.

    python3 -m pytest tests/ -v
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import bench as bench_mod  # noqa: E402
import configs as cfg  # noqa: E402
import env_record  # noqa: E402
import spec_bench  # noqa: E402
from llamacpp import (  # noqa: E402
    Client,
    MeasurementError,
    Server,
    Timings,
    check_measurement,
    derive_timeout,
    estimate_seconds,
    summarize,
    vram_used_mb,
)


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


class TestMeasurementIntegrity:
    """The measurement layer must not be able to record a measurement of nothing.

    Both of these map to real incidents: a thinking-only completion returned
    empty content and was written out with `ok: true`, and a zero-token decode
    was persisted as `tg_tokens_per_second: 0`. A rate computed from zero
    tokens is an absent measurement, not a slow one.
    """

    def test_zero_token_decode_is_rejected(self) -> None:
        with pytest.raises(MeasurementError):
            check_measurement(Timings(predicted_n=0))

    def test_normal_decode_passes(self) -> None:
        check_measurement(Timings(predicted_n=128, predicted_per_second=40.0))

    def test_empty_content_is_rejected_when_expected(self) -> None:
        with pytest.raises(MeasurementError) as excinfo:
            check_measurement(Timings(predicted_n=400), content="", expect_content=True)
        assert "thinking" in str(excinfo.value)

    def test_content_is_not_required_for_raw_completions(self) -> None:
        # bench.py measures engine throughput on a raw completion and does not
        # inspect the text, so it must not demand content.
        check_measurement(Timings(predicted_n=128), content=None, expect_content=False)

    def test_speculation_enabled_but_no_drafts_is_rejected(self) -> None:
        with pytest.raises(MeasurementError) as excinfo:
            check_measurement(Timings(predicted_n=128), drafts=0, expect_spec=True)
        assert "no drafts" in str(excinfo.value)

    def test_every_failed_precondition_is_named(self) -> None:
        with pytest.raises(MeasurementError) as excinfo:
            check_measurement(
                Timings(predicted_n=0), content="", expect_content=True,
                drafts=0, expect_spec=True,
            )
        message = str(excinfo.value)
        assert "0 tokens" in message and "thinking" in message and "no drafts" in message


class TestDerivedTimeout:
    """The estimator and the HTTP timeout must not be able to disagree.

    That inconsistency is what silently killed seven 262K measurements: a 768s
    prefill against a 300s client timeout, with results written only at the end.
    """

    def test_timeout_is_never_shorter_than_the_estimated_work(self) -> None:
        for tokens in (0, 8_192, 32_768, 131_072, 262_144):
            chars = tokens * 3  # the derive_timeout assumption
            assert derive_timeout(chars, 128) >= estimate_seconds(tokens, 128)

    def test_full_context_run_cannot_be_killed_mid_prefill(self) -> None:
        # 262144 tokens must derive a timeout comfortably above the ~13 minutes
        # the prefill actually takes.
        assert derive_timeout(262_144 * 3, 128) > 900

    def test_timeout_scales_with_the_prompt(self) -> None:
        assert derive_timeout(10_000, 128) < derive_timeout(1_000_000, 128)


class TestRepStatistics:
    """Per-rep spread, because medians alone hid the noise floor."""

    def test_reports_n_median_and_spread(self) -> None:
        stats = summarize([100.0, 101.0, 99.0])
        assert stats["n"] == 3
        assert stats["median"] == 100.0
        assert stats["sd"] > 0

    def test_mde_shrinks_as_reps_rise(self) -> None:
        one = summarize([100.0])["mde_pct"]
        many = summarize([100.0, 100.5, 99.5, 100.2, 99.8, 100.1])["mde_pct"]
        assert many < one

    def test_single_rep_mde_is_large_not_zero(self) -> None:
        # SD is undefined at n=1. Reporting MDE as 0 there would be the worst
        # possible answer -- it would let a single-rep run pass any gate -- so
        # the assumed CV is used and the result is honestly large.
        stats = summarize([100.0])
        assert stats["cv_source"] == "assumed"
        assert stats["mde_pct"] > 3.0

    def test_multi_rep_uses_the_measured_spread(self) -> None:
        stats = summarize([100.0, 100.9])
        assert stats["cv_source"] == "measured"
        assert stats["mde_pct"] > 1.0

    def test_empty_input_is_handled(self) -> None:
        assert summarize([])["n"] == 0


class TestPartialResults:
    """A killed run must leave what it had. Results used to be written only at
    the very end, so an interrupted sweep lost everything -- twice, once at
    ~90% of a long run."""

    def test_appends_one_json_line_per_measurement(self, tmp_path: Path) -> None:
        path = tmp_path / "partial.jsonl"
        for tokens in (0, 8192):
            ok = bench_mod.append_partial(
                path,
                bench_mod.Measurement(
                    config="kv4", ctx=32768, target_prompt_tokens=tokens,
                    actual_prompt_tokens=tokens, tg_tokens_per_second=40.0,
                ),
            )
            assert ok
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(lines) == 2
        assert [line["target_prompt_tokens"] for line in lines] == [0, 8192]

    def test_creates_the_directory_if_missing(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "partial.jsonl"
        assert bench_mod.append_partial(
            path, bench_mod.Measurement(config="kv4", ctx=1, target_prompt_tokens=0)
        )
        assert path.exists()

    def test_a_bad_path_returns_false_instead_of_raising(self, tmp_path: Path) -> None:
        # The safety net must never take down a measurement in progress.
        unwritable = tmp_path / "afile"
        unwritable.write_text("not a directory")
        ok = bench_mod.append_partial(
            unwritable / "nested.jsonl",
            bench_mod.Measurement(config="kv4", ctx=1, target_prompt_tokens=0),
        )
        assert ok is False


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


# --- runtime-environment record -------------------------------------------
#
# The point of these is the one property the old JSON did not have: two runs
# must be distinguishable from their JSON alone. A path and a model filename
# are not enough -- the released launcher is a 17,896-byte stub, and an A/B
# compared the fat multi-arch release against a local gfx1201-only build and
# blamed an 8-9% difference on a patch that was not the only variable.

STUB = b"#!stub launcher, identical bytes in both builds\n"


def _rocm_smi_json(command: list[str]) -> str:
    """Canned rocm-smi output, shaped like the real thing on this box."""
    if "--showproductname" in command:
        return json.dumps(
            {
                "card0": {"Card Series": "AMD Radeon RX 9070 XT", "GFX Version": "gfx1201"},
                "card1": {"Card Series": "AMD Ryzen 7 7700X 8-Core Processor"},
            }
        )
    if "--showpids" in command:
        return json.dumps({"system": {"PID1281": "llama-server, 1, 716824576, 0, unknown"}})
    return json.dumps(
        {
            "card0": {
                "Temperature (Sensor edge) (C)": "48.0",
                "Temperature (Sensor junction) (C)": "54.0",
                "Temperature (Sensor memory) (C)": "66.0",
                "sclk clock speed:": "(243Mhz)",
                "sclk clock level:": "S",
                "mclk clock speed:": "(96Mhz)",
                "Performance Level": "auto",
                "VRAM Total Memory (B)": "17095983104",
                "VRAM Total Used Memory (B)": "982188032",
            }
        }
    )


@pytest.fixture
def env_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the file-hash cache out of bench/results/ during tests."""
    monkeypatch.setattr(env_record, "CACHE_PATH", tmp_path / ".env_cache.json")
    return tmp_path


@pytest.fixture
def fake_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every external tool the recorder runs, faked. No rocm-smi, no GPU."""

    def run(command: list[str], *_a: object, **_kw: object) -> subprocess.CompletedProcess:
        command = [str(part) for part in command]
        if command[0].endswith("rocm-smi"):
            return subprocess.CompletedProcess(command, 0, _rocm_smi_json(command), "")
        if command[0] == "modinfo":
            field = command[2]
            value = {
                "filename": "/lib/modules/7.1.9-200.fc44.x86_64/amdgpu.ko.xz",
                "vermagic": "7.1.9-200.fc44.x86_64 SMP preempt mod_unload",
            }[field]
            return subprocess.CompletedProcess(command, 0, value + "\n", "")
        if command[0] == "hipconfig":
            return subprocess.CompletedProcess(command, 0, "7.2.53211-e1a6bc5663\n", "")
        if command[0].endswith("llama-server"):
            return subprocess.CompletedProcess(
                command, 0, "version: 0.2.0-dev (build 10685, commit abc)\n", ""
            )
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(subprocess, "run", run)


def _write_gguf(path: Path, *, arch: str = "qwen35", ctx: int = 262144, file_type: int = 141) -> Path:
    """A minimal but byte-correct GGUF header, arrays and all."""

    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    entries = [
        ("general.architecture", 8, string(arch)),
        (f"{arch}.context_length", 4, struct.pack("<I", ctx)),
        ("general.file_type", 4, struct.pack("<I", file_type)),
        # An array of strings, to prove arrays are skipped rather than misread.
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + string("a") + string("bb") + string("ccc")),
    ]
    body = b"".join(
        struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", vtype) + payload
        for key, vtype, payload in entries
    )
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(entries))
    path.write_bytes(header + body)
    return path


class TestEnvRecordProbes:
    """Every probe is independent, and a dead one records null plus a reason."""

    def test_a_missing_binary_records_null_and_a_reason(
        self, tmp_path: Path, env_cache: Path, fake_tools: None
    ) -> None:
        record = env_record.collect(binary=str(tmp_path / "absent"), model=None)
        assert record["binary"]["sha256"] is None
        assert "not a file" in record["errors"]["binary.path"]
        # The rest of the record still exists: one dead probe is not a dead run.
        assert record["host"]["cpu"]
        assert record["model"]["sha256"] is None

    def test_a_failing_rocm_smi_does_not_break_the_record(
        self, tmp_path: Path, env_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binary = tmp_path / "llama-server"
        binary.write_bytes(STUB)

        def boom(*_a: object, **_k: object) -> None:
            raise FileNotFoundError("rocm-smi")

        monkeypatch.setattr(subprocess, "run", boom)
        record = env_record.collect(binary=str(binary), model=None)

        assert record["machine_state"]["before"]["vram_used_mb"] is None
        assert record["machine_state"]["before"]["temp_edge_c"] is None
        assert any("rocm-smi" in reason for reason in record["errors"].values())
        # File-backed probes are unaffected by a broken rocm-smi.
        assert record["binary"]["sha256"]

    def test_record_never_raises_when_everything_is_missing(
        self, tmp_path: Path, env_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise OSError("everything is broken")

        monkeypatch.setattr(subprocess, "run", boom)
        monkeypatch.setattr(env_record, "BUILD_SCRIPT", tmp_path / "absent.sh")
        monkeypatch.setattr(env_record, "BUILD_DIR_CANDIDATES", (None,))
        record = env_record.collect(binary=str(tmp_path / "nope"), model=str(tmp_path / "nope.gguf"))
        assert record["binary"]["sha256"] is None
        assert record["errors"]

    def test_machine_state_parses_the_columns_it_needs(
        self, tmp_path: Path, env_cache: Path, fake_tools: None
    ) -> None:
        state = env_record.machine_state()
        assert state["gpu"] == "AMD Radeon RX 9070 XT"
        assert state["gfx_target"] == "gfx1201"
        assert state["vram_used_mb"] == pytest.approx(982188032 / 1024 / 1024, abs=0.05)
        assert state["vram_total_mb"] == pytest.approx(17095983104 / 1024 / 1024, abs=0.05)
        assert state["temp_edge_c"] == 48.0
        assert state["sclk_mhz"] == 243.0
        assert state["sclk_level"] == "S"
        assert state["perf_level"] == "auto"
        assert state["gpu_pids"] == [
            {"pid": 1281, "name": "llama-server", "gpu": "1", "vram_bytes": 716824576}
        ]


class TestModelIdentity:
    def test_reads_the_gguf_header_without_a_dependency(self, tmp_path: Path) -> None:
        path = _write_gguf(tmp_path / "m.gguf")
        info = env_record.read_gguf_metadata(path)
        assert info["architecture"] == "qwen35"
        assert info["n_ctx_train"] == 262144
        assert info["file_type"] == 141
        assert info["kv_count"] == 4
        # An unknown fork-specific type is reported as the raw integer, not
        # guessed from the filename.
        assert info["file_type_name"] is None

    def test_a_known_file_type_is_named(self, tmp_path: Path) -> None:
        path = _write_gguf(tmp_path / "m.gguf", file_type=15)
        assert env_record.read_gguf_metadata(path)["file_type_name"] == "MOSTLY_Q4_K_M"

    def test_a_non_gguf_pack_records_the_reason(
        self, tmp_path: Path, env_cache: Path, fake_tools: None
    ) -> None:
        path = tmp_path / "not.gguf"
        path.write_bytes(b"this is not a GGUF file")
        errors: dict[str, str] = {}
        record = env_record.model_identity(str(path), errors)
        assert record["gguf"] is None
        assert record["sha256"], "the hash is still recorded when the header is unreadable"
        assert "not a GGUF file" in errors["model.gguf"]


class TestBuildRecipe:
    def test_recipe_hash_tracks_the_cmake_flags(
        self, tmp_path: Path, env_cache: Path, fake_tools: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = tmp_path / "build.sh"
        script.write_text(
            "cmake -S src -B build -G Ninja \\\n"
            "    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201\n"
        )
        monkeypatch.setattr(env_record, "BUILD_SCRIPT", script)
        monkeypatch.setattr(env_record, "BUILD_DIR_CANDIDATES", (None,))
        binary = tmp_path / "llama-server"
        binary.write_bytes(STUB)

        lean = env_record.build_recipe(str(binary), {})
        assert lean["source"] == "build_prism.sh"
        assert "-DAMDGPU_TARGETS=gfx1201" in lean["flags"]
        assert lean["script_sha256"]

        # The confound this exists to catch: same patch, different ISA targets.
        script.write_text(
            "cmake -S src -B build -G Ninja \\\n"
            "    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201;gfx1100\n"
        )
        fat = env_record.build_recipe(str(binary), {})
        assert fat["recipe_hash"] != lean["recipe_hash"]

    def test_a_build_tree_supplies_the_real_configuration(
        self, tmp_path: Path, env_cache: Path, fake_tools: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build = tmp_path / "build-ninja"
        build.mkdir()
        (build / "CMakeCache.txt").write_text(
            "//comment\n"
            "AMDGPU_TARGETS:UNINITIALIZED=gfx1201\n"
            "GGML_HIP:BOOL=ON\n"
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "SOME_UNRELATED_DIR:PATH=/tmp\n"
            "CMAKE_CXX_FLAGS-ADVANCED:INTERNAL=1\n"
        )
        binary = build / "llama-server"
        binary.write_bytes(STUB)
        monkeypatch.setattr(env_record, "BUILD_DIR_CANDIDATES", (build,))

        recipe = env_record.build_recipe(str(binary), {})
        assert recipe["source"] == "cmake_cache"
        assert "AMDGPU_TARGETS=gfx1201" in recipe["flags"]
        assert "GGML_HIP=ON" in recipe["flags"]
        # Noise is filtered: unrelated cache keys and cmake's -ADVANCED markers.
        assert not any("SOME_UNRELATED_DIR" in flag for flag in recipe["flags"])
        assert not any("-ADVANCED" in flag for flag in recipe["flags"])


class TestRunsAreDistinguishable:
    def test_two_builds_of_the_same_stub_are_told_apart_by_their_shared_objects(
        self, tmp_path: Path, env_cache: Path, fake_tools: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The measured confound, as a test.

        Identical launcher bytes in `bin/llama-server`; different kernels in
        `libggml-hip.so` beside it. Hashing the executable alone calls these two
        runs identical.
        """
        monkeypatch.setattr(env_record, "BUILD_DIR_CANDIDATES", (None,))
        monkeypatch.setattr(env_record, "BUILD_SCRIPT", tmp_path / "absent.sh")

        records = []
        for name, kernels in (("release", b"fat multi-arch kernels"), ("local", b"gfx1201 only")):
            directory = tmp_path / name
            directory.mkdir()
            (directory / "llama-server").write_bytes(STUB)
            (directory / f"libggml-hip.so").write_bytes(kernels)
            (directory / "libggml.so").symlink_to("libggml-hip.so")
            records.append(env_record.collect(str(directory / "llama-server"), None))

        release, local = records
        assert release["binary"]["sha256"] == local["binary"]["sha256"], "same stub"
        assert release["binary"]["libs_sha256"] != local["binary"]["libs_sha256"]
        # Symlinks to the same file are de-duplicated, not hashed twice.
        assert len(release["binary"]["libs"]) == 1
        assert json.dumps(release, sort_keys=True) != json.dumps(local, sort_keys=True)

    def test_write_outputs_persists_the_environment(
        self, tmp_path: Path, env_cache: Path, fake_tools: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(bench_mod, "RESULTS_DIR", tmp_path)
        binary = tmp_path / "llama-server"
        binary.write_bytes(STUB)
        (tmp_path / "libggml-hip.so").write_bytes(b"kernels")
        model = _write_gguf(tmp_path / "m.gguf")

        environment = env_record.collect(str(binary), str(model))
        env_record.close_machine_state(environment)
        run = bench_mod.RunResult(
            config="kv4", flags=[], ctx=8192, binary=str(binary), model=str(model)
        )
        bench_mod.write_outputs([run], "env-stamp", environment)

        data = json.loads((tmp_path / "run-env-stamp.json").read_text())
        assert data["environment"]["binary"]["sha256"]
        assert data["environment"]["binary"]["libs"][0]["name"] == "libggml-hip.so"
        assert data["environment"]["model"]["gguf"]["n_ctx_train"] == 262144
        assert data["environment"]["runtime"]["rocm_version"] or data["environment"]["errors"]
        assert data["environment"]["machine_state"]["after"] is not None
        # The `host` block survives for readers of the old shape, probed.
        assert data["host"]["gfx_target"] == "gfx1201"
        assert data["runs"][0]["config"] == "kv4"

    def test_the_host_block_is_no_longer_a_string_literal(self) -> None:
        source = Path(bench_mod.__file__).read_text()
        assert "AMD Ryzen 7 7700X" not in source
        assert "Radeon RX 9070 XT" not in source


class TestSpeculationArms:
    """The ngram arms are a flag surface, and one flag on it is a trap.

    None of the tuning arms has been run. What is checkable without a GPU is
    that each one is a *well-formed* invocation and that no arm reaches for the
    flag that does nothing.
    """

    def test_every_arm_sets_a_spec_type_with_paired_values(self) -> None:
        # "none" is the control arm -- no speculation at all, so no flags. Every
        # other arm must name its type and pair each flag with a value.
        assert spec_bench.SPEC_FLAGS["none"] == []
        for name, flags in spec_bench.SPEC_FLAGS.items():
            if name == "none":
                continue
            assert flags[:1] == ["--spec-type"], f"{name} does not set --spec-type"
            assert len(flags) % 2 == 0, f"{name} has a dangling flag: {flags}"
            for flag, value in zip(flags[::2], flags[1::2]):
                # "-md" is a short alias and is as valid as "--model-draft".
                assert flag.startswith("-"), f"{name}: {flag!r} is not a flag"
                assert value and not value.startswith("-"), (
                    f"{name}: {flag} has no value (got {value!r})"
                )

    def test_the_draft_model_flag_is_used_only_where_it_does_something(self) -> None:
        # --spec-draft-n-max is for draft *models*. For the ngram types the
        # draft length is size_m (common/speculative.cpp:3047-3048), so the flag
        # silently changes nothing there -- which is how the ngram surface went
        # unvaried through every measurement in bench/RESULTS.md. The rule is
        # therefore directional, not "never use it": absent on every ngram arm,
        # and pinned on every arm that carries a draft model, because there the
        # flag IS the draft length.
        for name, flags in spec_bench.SPEC_FLAGS.items():
            pairs = list(zip(flags[::2], flags[1::2]))
            spec_types = [v for f, v in pairs if f == "--spec-type"]
            is_ngram = any(v.startswith("ngram-") for v in spec_types)
            carries_model = "@DRAFT@" in flags
            if is_ngram:
                assert "--spec-draft-n-max" not in flags, (
                    f"{name} is an ngram arm; --spec-draft-n-max does nothing there"
                )
                assert "--spec-draft-n-min" not in flags, name
            if carries_model:
                assert "--spec-draft-n-max" in flags, (
                    f"{name} carries a draft model but does not pin its draft length"
                )
                assert "--spec-type" in flags, name

    def test_arm_names_survive_the_runs_list(self) -> None:
        # --runs is a comma-separated list and main() rejects unknown names, so
        # a name must not carry the separator or surrounding whitespace.
        for name in spec_bench.SPEC_FLAGS:
            assert "," not in name, name
            assert name.strip() == name, name
            assert name, "an empty arm name cannot be selected"

    def test_arms_are_distinct(self) -> None:
        seen: dict[tuple[str, ...], str] = {}
        for name, flags in spec_bench.SPEC_FLAGS.items():
            key = tuple(flags)
            assert key not in seen, f"{name} duplicates {seen[key]}'s flags"
            seen[key] = name

    def test_every_flag_exists_in_the_fork_it_runs_against(self) -> None:
        """A flag that the binary rejects would waste a server launch per arm."""
        fork = Path(os.environ.get("PRISM_SRC", Path.home() / "src" / "prism-llama-src"))
        arg_cpp = fork / "common" / "arg.cpp"
        if not arg_cpp.exists():
            pytest.skip(
                f"{arg_cpp} is absent -- the fork is a separate checkout and is not "
                "part of this repo. Run this on a box that has it."
            )
        # Options are registered as {"--flag"} or {"--flag", "--alias"} in
        # add_opt(common_arg(...)) calls; match the quoted spellings.
        source = arg_cpp.read_text()
        registered = set(re.findall(r'"(--[a-z0-9-]+)"', source))
        # "@DRAFT@" is a value supplied at launch, not a flag to look up.
        wanted = {
            flag
            for flags in spec_bench.SPEC_FLAGS.values()
            for flag in flags[::2]
            if flag != "@DRAFT@"
        }
        # Short aliases are registered as {"-md", "--model-draft"}, so the long
        # spelling is in `registered`; check the short one appears quoted.
        missing = sorted(
            f for f in wanted
            if f not in (registered if f.startswith("--") else set(re.findall(r'"(-[a-z]+)"', source)))
        )
        assert not missing, f"flags absent from {arg_cpp}: {missing}"

    def test_arm_type_names_exist_in_the_fork(self) -> None:
        fork = Path(os.environ.get("PRISM_SRC", Path.home() / "src" / "prism-llama-src"))
        speculative = fork / "common" / "speculative.cpp"
        if not speculative.exists():
            pytest.skip(f"{speculative} is absent (the fork is a separate checkout)")
        source = speculative.read_text()
        for name, flags in spec_bench.SPEC_FLAGS.items():
            if flags == ["--spec-type", "none"] or name == "none":
                continue
            for flag, value in zip(flags[::2], flags[1::2]):
                if flag == "--spec-type":
                    assert f'"{value}"' in source, f"{name}: no spec type {value!r} in the fork"
