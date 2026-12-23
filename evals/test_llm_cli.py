"""Tests for the stable local-ai orchestration behaviors."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm


def _write_weight(path: Path) -> None:
    header = b'{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    prefix = len(header).to_bytes(8, "little") + header
    path.write_bytes(prefix + b"\0" * (1024 * 1024 - len(prefix)))


def _config(tmp_path: Path) -> dict:
    return {
        "models": {
            "root": tmp_path / "models",
            "registry": tmp_path / "models.local.json",
        },
        "endpoints": {
            "llamacpp": {"base_url": "http://127.0.0.1:9001/v1"},
            "mlx": {"base_url": "http://127.0.0.1:9002/v1"},
            "omlx": {"base_url": "http://127.0.0.1:9003/v1"},
            "lmstudio": {"base_url": "http://127.0.0.1:9004/v1"},
        },
    }


def test_status_probes_configured_urls_instead_of_fixed_ports(tmp_path):
    config = _config(tmp_path)
    seen = []

    rows = llm.collect_status(config, probe=lambda url, _headers: seen.append(url) or (False, None))

    assert seen == [
        "http://127.0.0.1:9001/v1",
        "http://127.0.0.1:9002/v1",
        "http://127.0.0.1:9004/v1",
        "http://127.0.0.1:9003/v1",
    ]
    assert [row[0] for row in rows] == ["llama.cpp", "direct MLX", "LM Studio", "oMLX"]


def test_model_sync_writes_configured_registry_from_configured_root(tmp_path):
    config = _config(tmp_path)
    root = config["models"]["root"]
    model = root / "org" / "Fixture-4bit"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "tokenizer.json").write_text("{}")
    _write_weight(model / "model.safetensors")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "_schema_version": 1,
        "defaults": {},
        "model_families": [{
            "id": "fixture",
            "name": "Fixture",
            "family": "fixture",
            "mlx_patterns": ["Fixture-4bit"],
            "gguf_patterns": [],
        }],
    }))

    count = llm.sync_models(config, catalog=catalog, known_only=False)

    registry = json.loads(config["models"]["registry"].read_text())
    assert count == 1
    assert registry["model_families"][0]["mlx"][0]["repo"] == str(model)


def test_auto_backend_uses_the_configured_registry(tmp_path, monkeypatch):
    registry = tmp_path / "custom-models.json"
    seen = []

    def resolve(_selector, backend, config_path):
        seen.append((backend, config_path))
        return {"exists": backend == "mlx"}

    monkeypatch.setattr(llm.model_registry, "resolve", resolve)

    assert llm._auto_backend("fixture", registry) == "mlx"
    assert seen == [("llamacpp", registry), ("mlx", registry)]


def test_help_alias_and_pasted_nbsp(capsys):
    import pytest
    for command in (["help"], ["help\u00a0"], ["--help"]):
        with pytest.raises(SystemExit) as exc:
            llm.main(command)
        assert exc.value.code == 0
        output = capsys.readouterr().out
        assert output.startswith("usage: llm ")
        assert "local-ai" not in output


def test_help_subcommand(capsys):
    import pytest
    with pytest.raises(SystemExit) as exc:
        llm.main(["help", "serve"])
    assert exc.value.code == 0
    assert "usage: llm serve" in capsys.readouterr().out


def test_explicit_context_forwarded_to_launcher(monkeypatch):
    seen = []
    monkeypatch.setattr(llm.os, "execv", lambda _path, cmd: seen.append(cmd))
    llm.main(["serve", "fixture", "--backend", "mlx", "--ctx", "131072", "--dry-run"])
    assert seen[-1][-2:] == ["--ctx", "131072"]


def test_omlx_serve_and_restart_dry_run_use_the_catalog_launcher(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(llm, "_load_local", lambda _args: _config(tmp_path))
    monkeypatch.setattr(llm.os, "execv", lambda _path, cmd: seen.append(cmd))

    def unexpected_stop(*_args, **_kwargs):
        raise AssertionError("a dry run must not stop the listening service")

    monkeypatch.setattr(llm.serving_lifecycle, "stop", unexpected_stop)
    llm.main(["serve", "--backend", "omlx", "--dry-run"])
    llm.main(["restart", "--backend", "omlx", "--dry-run"])
    assert seen[0] == [str(llm.SERVE_SH), "--backend", "omlx", "--dry-run"]
    assert seen[1] == [str(llm.SERVE_SH), "--backend", "omlx", "9003", "--dry-run"]


def test_omlx_lifecycle_ignores_an_unrelated_listener(monkeypatch):
    life = llm.serving_lifecycle
    monkeypatch.setattr(life, "port_pids", lambda _port: (12345,))
    monkeypatch.setattr(life, "_listener", lambda pid, port: None)

    def unexpected_io(*_args, **_kwargs):
        raise AssertionError("must not probe or stop the unrelated listener")

    monkeypatch.setattr(life, "_omlx_health", unexpected_io)
    monkeypatch.setattr(life.subprocess, "run", unexpected_io)
    state, = life.inspect(((18333, "oMLX"),), omlx_port=18333)
    assert state.listening and not state.up and not state.owned
    assert life.stop(18333, require_omlx=True)[0] is False


def test_omlx_status_recognizes_the_bundle_process_title_and_unloaded_catalog(monkeypatch):
    life = llm.serving_lifecycle
    monkeypatch.setattr(life, "port_pids", lambda _port: (12345,))
    process = SimpleNamespace(pid=12345, cwd=lambda: str(life.ROOT),
                              environ=lambda: {"OMLX_PORT": "18333"},
                              cmdline=lambda: ["omlx-server"], is_running=lambda: True)
    monkeypatch.setattr(life.psutil, "Process", lambda _pid: process)
    monkeypatch.setattr(life, "_omlx_health", lambda _port, _pids: (True, 0))
    state, = life.inspect(((18333, "oMLX"),), omlx_port=18333)
    assert state.up and state.owned and state.loaded_count == 0
    assert state.model is None


def test_restart_recognizes_legacy_omlx_on_an_explicit_port(monkeypatch, tmp_path):
    life = llm.serving_lifecycle
    port = 9010
    launch = life.Launch("omlx", port, (), {"OMLX_PORT": str(port)})
    proc = SimpleNamespace(pid=4321)
    monkeypatch.setattr(llm, "_load_local", lambda _args: _config(tmp_path))
    monkeypatch.setattr(life, "port_pids", lambda _port: (4321,))
    monkeypatch.setattr(life, "_listener", lambda _pid, _port: life.Listener(proc, launch))
    calls = []
    monkeypatch.setattr(llm.os, "execv", lambda _path, argv: calls.append(argv))

    llm.main(["restart", "--port", str(port), "--dry-run"])

    assert calls == [[str(llm.SERVE_SH), "--backend", "omlx", str(port), "--dry-run"]]


def test_restart_keeps_the_active_mlx_kv_command(monkeypatch, tmp_path):
    life = llm.serving_lifecycle
    config = _config(tmp_path)
    model = tmp_path / "Model With Spaces"
    model.mkdir()
    argv = (".venv/bin/python3", "scripts/mlx_vlm_server.py", "--fatal-worker",
            "--model", str(model), "--host", "127.0.0.1", "--port", "9002",
            "--kv-bits", "4", "--kv-quant-scheme", "uniform", "--max-tokens", "1024")
    server_env = {"HF_HUB_OFFLINE": "1", "MLX_REPETITION_CONTEXT_SIZE": "2048"}
    marker = json.dumps([str(life.ROOT), 4321, "mlx-kv", 9002, argv, server_env])
    proc = SimpleNamespace(pid=4321, cwd=lambda: str(life.ROOT), is_running=lambda: True,
                           environ=lambda: {life.LAUNCH_MARKER: marker, "API_KEY": "fixture"})
    monkeypatch.setattr(llm, "_load_local", lambda _args: config)
    monkeypatch.setattr(life, "port_pids", lambda port: (4321,) if port == 9002 else ())
    monkeypatch.setattr(life.psutil, "Process", lambda _pid: proc)
    calls = []
    monkeypatch.setattr(life, "launch_on_port", lambda launch, **kwargs: calls.append((launch, kwargs)))

    llm.main(["restart", "--backend", "mlx-kv"])

    launch = life.Launch("mlx-kv", 9002, argv, server_env)
    assert calls == [(launch, {"lmstudio_port": 9004, "replace_current": True,
                               "expected": (life.Listener(proc, launch),)})]


def test_legacy_mlx_restart_uses_venv_from_outside_the_repo(monkeypatch, tmp_path):
    life = llm.serving_lifecycle
    monkeypatch.chdir(tmp_path)
    args = ("--model", "/models/Model With Spaces", "--port", "9002", "--kv-bits", "8")
    argv = ("/Library/Frameworks/Python.framework/Python", "scripts/mlx_vlm_server.py", *args)
    launch = life._legacy_launch(argv, {"HF_HUB_OFFLINE": "1"}, 9002)
    assert launch is not None
    assert launch.backend == "mlx-kv"
    assert launch.argv == (".venv/bin/python3", "scripts/mlx_vlm_server.py", *args)


def test_cli_relative_config_and_backend_port_follow_the_caller(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_AI_CONFIG", "custom config.toml")
    config_path = tmp_path / "custom config.toml"
    config_path.write_text('[endpoints.llamacpp]\nbase_url = "http://127.0.0.1:9001/v1"\n')
    calls = []
    monkeypatch.setattr(llm.os, "execv", lambda _path, argv: calls.append(argv))

    llm.main(["use", "fixture", "--backend", "llamacpp"])

    assert llm.os.environ["LOCAL_AI_CONFIG"] == str(config_path)
    assert calls == [[str(llm.SERVE_SH), "fixture", "--backend", "llamacpp", "9001", "--replace-managed"]]


def test_bulk_and_explicit_stop_protect_foreign_and_lmstudio_listeners(monkeypatch, tmp_path):
    life = llm.serving_lifecycle
    config = _config(tmp_path)
    monkeypatch.setattr(llm, "_load_local", lambda _args: config)

    fixture_pid = 12345
    identity = SimpleNamespace(pid=fixture_pid, cwd=lambda: str(life.ROOT), is_running=lambda: True,
                               environ=lambda: {}, cmdline=lambda: ["python3", "-m", "http.server"],
                               terminate=lambda: pytest.fail("foreign listener was signaled"))
    monkeypatch.setattr(life.psutil, "Process", lambda _pid: identity)
    monkeypatch.setattr(life, "port_pids", lambda port: (fixture_pid,) if port in (9001, 9004) else ())
    monkeypatch.setattr(life, "reachable", lambda _port: True)

    llm.main(["stop", "--all"])
    with pytest.raises(SystemExit, match="^1$"):
        llm.main(["stop", "--port", "9001"])
    with pytest.raises(SystemExit, match="belongs to LM Studio"):
        llm.main(["stop", "--port", "9004"])
    with pytest.raises(SystemExit, match="belongs to LM Studio"):
        llm.main(["use", "fixture", "--backend", "mlx", "--port", "9004"])


def test_model_inspection_resolves_alias_before_policy(monkeypatch, capsys):
    monkeypatch.setattr(llm.model_registry, 'resolve', lambda *args: {'path':'/models/example'})
    import model_policy
    monkeypatch.setattr(model_policy, 'resolve_policy', lambda path, backend: {'model_type':'fixture','path':path,'backend':backend})
    llm.main(['models','inspect','fixture','--backend','mlx'])
    assert json.loads(capsys.readouterr().out) == {'model_type':'fixture','path':'/models/example','backend':'mlx'}


def test_retitle_requires_matching_omlx_birth_time(tmp_path, monkeypatch):
    life = llm.serving_lifecycle
    identity = tmp_path / "identity"
    monkeypatch.setattr(life, "_omlx_identity", lambda port: identity)
    process = SimpleNamespace(pid=12345, cwd=lambda: str(life.ROOT), environ=lambda: {},
                              cmdline=lambda: ["omlx-server", "", ""], is_running=lambda: True,
                              create_time=lambda: 123.5)
    monkeypatch.setattr(life.psutil, "Process", lambda pid: process)
    assert life._listener(12345, 18333) is None
    identity.write_text(life.json.dumps([str(life.ROOT), 18333, 12345, 123.4]))
    assert life._listener(12345, 18333) is None
    identity.write_text(life.json.dumps([str(life.ROOT), 18333, 12345, 123.5]))
    assert life._listener(12345, 18333).launch.backend == "omlx"
