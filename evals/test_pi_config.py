"""Pi merge safety and policy ownership, without inference."""
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local_config
import pi_config


@pytest.fixture(autouse=True)
def isolated_machine(tmp_path, tmp_path_factory, monkeypatch):
    config = tmp_path_factory.mktemp("machine") / "test.toml"
    config.write_text(f'[models]\nregistry = "{tmp_path / "absent.json"}"\n')
    monkeypatch.setenv("LOCAL_AI_CONFIG", str(config))


def seed(tmp_path):
    models = {"providers": {"nvidia": {"apiKey": "keep-private"}, "custom": {"models": []}, "mlx": {"stale": True}}, "extra": {"preserve": True}}
    settings = {"theme": "dark", "packages": ["custom"], "terminal": {"x": True}}
    (tmp_path / "models.json").write_text(json.dumps(models))
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    return models, settings


def test_preview_apply_preserves_unowned_and_is_idempotent(tmp_path):
    models, settings = seed(tmp_path)
    config = local_config.load_config()
    config["endpoints"]["mlx"]["base_url"] = "http://127.0.0.1:9090/v1"
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert len(pi_config.sync(config, agent_dir=tmp_path)) == 2
    assert all(p.read_bytes() == source for p, source in originals.items())
    pi_config.sync(config, agent_dir=tmp_path, apply=True)
    updated = json.loads((tmp_path / "models.json").read_text())
    assert updated["providers"]["nvidia"] == models["providers"]["nvidia"]
    assert updated["providers"]["custom"] == models["providers"]["custom"]
    assert updated["extra"] == models["extra"]
    assert updated["providers"]["mlx"]["baseUrl"] == "http://127.0.0.1:9090/v1"
    assert json.loads((tmp_path / "settings.json").read_text()) == {**settings, **pi_config.DEFAULTS}
    for path, source in originals.items():
        assert next(tmp_path.glob(f"{path.name}.backup-*")).read_bytes() == source
    assert pi_config.sync(config, agent_dir=tmp_path, apply=True) == []
    assert len(list(tmp_path.glob("*.backup-*"))) == 2


@pytest.mark.parametrize("bad", ["{broken", "[]", '{"providers": []}'])
def test_bad_models_fail_closed(tmp_path, bad):
    seed(tmp_path)
    (tmp_path / "models.json").write_text(bad)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError):
        pi_config.sync(local_config.load_config(), agent_dir=tmp_path, apply=True)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_bad_settings_prevents_models_write(tmp_path):
    seed(tmp_path)
    (tmp_path / "settings.json").write_text("null")
    original = (tmp_path / "models.json").read_bytes()
    with pytest.raises(ValueError):
        pi_config.sync(local_config.load_config(), agent_dir=tmp_path, apply=True)
    assert (tmp_path / "models.json").read_bytes() == original
    assert not list(tmp_path.glob("*.backup-*"))


def test_generic_gguf_budget_fits_smallest_installed_allocation(tmp_path, monkeypatch):
    config = local_config.load_config()
    registry = tmp_path / "registry.json"
    registry.touch()
    config["models"]["registry"] = registry
    rows = [
        {"backend": "llamacpp", "exists": True, "ctx_cap": 262144},
        {"backend": "llamacpp", "exists": True, "ctx_cap": 32768},
        {"backend": "llamacpp", "exists": False, "ctx_cap": 4096},
        {"backend": "mlx", "exists": True, "ctx_cap": 8192},
    ]
    monkeypatch.setattr(pi_config.model_registry, "iter_models", lambda path, *, machine_config: rows)
    providers = pi_config.desired_providers(config)
    model = next(m for m in providers["llamacpp"]["models"] if m["id"] == "local-llamacpp")
    assert (model["contextWindow"], model["maxTokens"]) == (32768, 16384)


def test_sampling_stays_server_side_and_remote_endpoint_fails(tmp_path):
    config = local_config.load_config()
    providers = pi_config.desired_providers(config)
    assert all("samplingParams" not in m and "samplingParamsByThinkingLevel" not in m for p in providers.values() for m in p["models"])
    template = json.loads(pi_config.TEMPLATE.read_text())
    template["providers"]["mlx"]["models"][0]["samplingParams"] = {"temperature": .7}
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    with pytest.raises(ValueError, match="delegate sampling"):
        pi_config.sync(config, agent_dir=tmp_path / "agent", template=path, apply=True)
    config["endpoints"]["mlx"]["base_url"] = "https://example.com:443/v1"
    with pytest.raises(ValueError, match="loopback"):
        pi_config.sync(config, agent_dir=tmp_path / "agent", apply=True)
    assert not (tmp_path / "agent").exists()


def test_omlx_locks_both_local_qwens_and_preserves_unrelated_models(tmp_path):
    models, settings = seed(tmp_path)
    qwen4 = {"id": "qwen4-35b-oq6e", "maxTokens": 4096, "compat": {"supportsStore": False},
             "samplingParamsByThinkingLevel": {"off": {"reasoning_effort": "off"}}}
    dense = {"id": "qwen3.8-27b"}
    models["providers"]["omlx"] = {
        "baseUrl": "http://127.0.0.1:18333/v1", "apiKey": "local-key", "models": [qwen4, dense, {"id": "other"}]
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps(models))
    pi_config.sync(local_config.load_config(), agent_dir=tmp_path, apply=True)
    provider = json.loads(path.read_text())["providers"]["omlx"]
    assert provider["apiKey"] == "local-key"
    assert provider["models"][2] == {"id": "other"}
    assert provider["models"][1]["id"] == dense["id"]
    assert provider["models"][1]["thinkingLevelMap"] == provider["models"][0]["thinkingLevelMap"]
    updated = provider["models"][0]
    assert updated["maxTokens"] == qwen4["maxTokens"]
    assert updated["reasoning"] is True
    assert "samplingParamsByThinkingLevel" not in updated
    assert updated["compat"] == {"supportsStore": False, "supportsReasoningEffort": True, "thinkingFormat": "qwen"}
    assert updated["thinkingLevelMap"] == {
        "off": None, "minimal": None, "low": None, "medium": None, "high": None, "xhigh": "xhigh", "max": None
    }
    assert json.loads((tmp_path / "settings.json").read_text()) == {**settings, **pi_config.DEFAULTS}


def test_symlink_fails_closed(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("{}")
    (tmp_path / "settings.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        pi_config.sync(local_config.load_config(), agent_dir=tmp_path, apply=True)
    assert target.read_text() == "{}"


def test_doctor_reports_drift_without_writing(tmp_path, monkeypatch):
    import local_doctor
    seed(tmp_path)
    real_sync = pi_config.sync
    monkeypatch.setattr(pi_config, "sync", lambda config: real_sync(config, agent_dir=tmp_path))
    checks = local_doctor.check_pi_config(local_config.load_config())
    assert [(c.code, c.severity) for c in checks] == [("pi.config", "WARN")]
    real_sync(local_config.load_config(), agent_dir=tmp_path, apply=True)
    assert local_doctor.check_pi_config(local_config.load_config())[0].severity == "OK"


@pytest.mark.skipif(os.environ.get('PI_WIRE_TEST') != '1', reason="Opt-in installed Pi loopback-only wire check")
@pytest.mark.parametrize("thinking", [None, "off", "low", "high", "xhigh", "max"])
def test_installed_pi_omits_sampling_on_wire(tmp_path, thinking):
    import os
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    executable = shutil.which("pi")
    if not executable:
        pytest.skip("Pi not installed")
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in [
                {"id": "test", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]},
                {"id": "test", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = local_config.load_config()
        for endpoint in config["endpoints"].values():
            endpoint["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
        agent = tmp_path / "agent"
        agent.mkdir()
        if thinking is not None:
            (agent / "models.json").write_text(json.dumps({"providers": {"omlx": {
                "baseUrl": f"http://127.0.0.1:{server.server_port}/v1",
                "api": "openai-completions", "apiKey": "dummy",
                "models": [{"id": "qwen4-35b-oq6e", "input": ["text"],
                            "contextWindow": 131072, "maxTokens": 32768}],
            }}}))
        pi_config.sync(config, agent_dir=agent, apply=True)
        selection = ["--model", "omlx/qwen4-35b-oq6e", "--thinking", thinking] if thinking is not None else []
        try:
            result = subprocess.run([executable, *selection, "--offline", "--no-session", "--no-tools", "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files", "--no-approve", "--system-prompt", "Wire test.", "--print", "Reply OK."], cwd=tmp_path, env={**os.environ, "PI_CODING_AGENT_DIR": str(agent), "PI_OFFLINE": "1"}, capture_output=True, text=True, timeout=30)
        finally:
            server.shutdown()
            thread.join(timeout=3)
    assert result.returncode == 0, result.stderr
    assert len(captured) == 1
    if thinking is None:
        assert captured[0]["model"] == "default_model"
        assert captured[0]["chat_template_kwargs"]["enable_thinking"] is True
        assert captured[0]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    else:
        assert captured[0]["model"] == "qwen4-35b-oq6e"
        assert captured[0]["reasoning_effort"] == "xhigh"
        assert captured[0]["enable_thinking"] is True
    forbidden = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"}
    assert not forbidden.intersection(captured[0]), sorted(captured[0])
