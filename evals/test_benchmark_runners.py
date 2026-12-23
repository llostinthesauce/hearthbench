"""Runner lifecycle regressions that can deadlock or leak sampling threads."""
from __future__ import annotations

import csv
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_llamacpp_api
import bench_mlx_api
import aggregate_results
import bench_llamacpp_raw
import bench_mlx_direct
from benchmark_csv import append_measurement


def test_llamacpp_api_starts_one_memory_sampler_per_attempt():
    source = inspect.getsource(bench_llamacpp_api.run_benchmark)

    assert source.count("sampler = MemSampler(); sampler.start()") == 1


def test_mlx_server_does_not_use_an_undrained_stderr_pipe():
    source = inspect.getsource(bench_mlx_api._start_server)

    assert "stderr=subprocess.PIPE" not in source


def test_ordinary_mlx_benchmark_uses_canonical_server_launcher():
    source = inspect.getsource(bench_mlx_api._start_server)

    assert 'serve_script = SCRIPT_DIR / "serve_local.sh"' in source
    assert '"--backend", backend' in source


def test_mlx_vlm_run_refuses_options_it_would_drop(monkeypatch):
    """A drafted or concurrent mlx_vlm speed run used to launch a plain
    `mlx_vlm.server` found on PATH — possibly not the core runtime at all —
    and quietly ignore the requested option, so the result measured something
    other than what was asked."""
    import pytest

    def refuse_launch(cmd, **_kwargs):
        raise AssertionError(f"must not launch a server: {cmd}")

    monkeypatch.setattr(bench_mlx_api.subprocess, "Popen", refuse_launch)
    with pytest.raises(ValueError, match="mlx_vlm"):
        bench_mlx_api._start_server("/models/vlm", 18085, draft_model="/models/draft",
                                    server="mlx_vlm")
    with pytest.raises(ValueError, match="mlx_vlm"):
        bench_mlx_api._start_server("/models/vlm", 18085, decode_concurrency=4,
                                    server="mlx_vlm")


@pytest.mark.parametrize("backend", ["llamacpp", "mlx"])
def test_failed_clamped_run_is_excluded_from_score(backend, tmp_path, monkeypatch):
    attempt = {"id": "pass_1_micro", "prompt": "sample", "ctx": 64, "gen_tokens": 8}
    monkeypatch.setattr(bench_llamacpp_raw.memutil, "virtual_memory", lambda: SimpleNamespace(percent=10))
    if backend == "llamacpp":
        monkeypatch.setattr(bench_llamacpp_raw.subprocess, "run",
                            lambda *a, **kw: subprocess.CompletedProcess(a, 7, "", ""))
        path = bench_llamacpp_raw.run_benchmark("sample.gguf", [attempt], tmp_path, ctx_cap=32)
        expected = "error:rc7"
    else:
        def failed_stream(*args, **kwargs):
            raise RuntimeError("interrupted")

        modules = (lambda *a, **kw: (object(), object()), failed_stream, lambda **kw: object(), object())
        monkeypatch.setattr(bench_mlx_direct, "_load_mlx_modules", lambda: modules)
        path = bench_mlx_direct.run_benchmark("sample", [attempt], tmp_path, ctx_cap=32)
        expected = "error:interrupted"

    with path.open(newline="") as handle:
        row, = csv.DictReader(handle)
    assert (row["status"], row["ctx_clamp"]) == (expected, "clamped_ctx_64_to_32")
    score = aggregate_results._score([aggregate_results._normalize(path, row, {})])
    assert score["ok_passes"] == 0
    assert score["ctx_clamps"] == ["clamped_ctx_64_to_32"]


def test_existing_csv_preserves_header_and_scoring_evidence(tmp_path):
    path = tmp_path / "old.csv"
    fields = ["backend", "status", "prompt_tps", "gen_tps", "token_count_method"]
    clamp = "clamped_ctx_64_to_32"
    path.write_text(",".join(fields) + "\n")
    base = dict(backend="LLAMACPP_RAW", prompt_tps=20, gen_tps=10, token_count_method="llama_bench_native")
    for status in ("ok", "timeout", "warn_bogus_tps"):
        append_measurement(path, fields + ["ctx_clamp"], {**base, "status": status, "ctx_clamp": clamp})
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == fields
        rows = list(reader)
    # Earlier writers stamped even a failed run with the success label.
    rows.append({**rows[0], "token_count_method": "none"})
    rows.append({**rows[0], "gen_tps": "0"})
    normalized = [aggregate_results._normalize(path, row, {}) for row in rows]
    assert [row["ok"] for row in normalized] == [True, False, False, False, False]
    assert [row["status"] for row in normalized[1:]] == [
        "timeout", "warn_bogus_tps", "unverified_legacy_clamp", "unverified_legacy_clamp",
    ]
    assert all(row["ctx_clamp"] == clamp for row in normalized)


@pytest.mark.parametrize("reported_depth,expected_status", [(24, "ok"), (0, "error:missing requested")])
def test_raw_decode_verifies_depth_and_uses_serving_build(tmp_path, monkeypatch, reported_depth, expected_status):
    server = tmp_path / "build" / "llama-server"
    monkeypatch.setenv("MODEL_SERVER_BINARY", str(server))
    monkeypatch.setattr(bench_llamacpp_raw.memutil, "virtual_memory", lambda: SimpleNamespace(percent=10))
    calls = []

    def run(args, **kwargs):
        assert Path(args[0]) == server.with_name("llama-bench")
        prompt, generate, depth = (int(args[args.index(flag) + 1]) for flag in ("-p", "-n", "-d"))
        calls.append((prompt, generate, depth))
        measurement = {"n_prompt": prompt, "n_gen": generate, "n_depth": reported_depth if generate else 0,
                       "build_number": 12977, "build_commit": "example", "avg_ts": 20}
        return subprocess.CompletedProcess(args, 0, json.dumps([measurement]), "")

    monkeypatch.setattr(bench_llamacpp_raw.subprocess, "run", run)
    path = bench_llamacpp_raw.run_benchmark("sample.gguf", [{"id": "sample", "ctx": 32, "gen_tokens": 8}],
                                            tmp_path, ctx_cap=32)
    with path.open(newline="") as handle:
        row, = csv.DictReader(handle)
    assert calls == [(32, 0, 0), (0, 8, 24)]
    assert row["status"].startswith(expected_status)
    if row["status"] == "ok":
        assert (row["decode_depth"], row["build_number"], row["build_commit"]) == ("24", "12977", "example")
