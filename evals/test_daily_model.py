"""The optional daily preset should never silently remap an explicit selection."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import daily_model
import llm
import local_config
import pi_config
import qwen_helper


@pytest.fixture
def daily(tmp_path, monkeypatch):
    path = tmp_path / "machine.toml"
    monkeypatch.setenv("LOCAL_AI_CONFIG", str(path))
    path.write_text(f"""[models]
registry = "{tmp_path}/absent.json"
root = "{tmp_path}"
[serving]
default_qwen = "qwen4"
[serving.omlx]
base_path = "{tmp_path}"
default_model = "qwen4-test"
""")
    weights = tmp_path / "models" / "org" / "Qwen4-test"
    weights.mkdir(parents=True)
    (weights / "tiktoken.model").write_text("fixture")
    (weights / "config.json").write_text("{}")
    header = b'{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    (weights / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 2**20)
    (tmp_path / "settings.json").write_text("{}")
    model = dict(
        is_default=True,
        model_alias="qwen4-test",
        max_context_window=196608,
        max_tokens=65536,
        forced_ct_kwargs=["reasoning_effort", "enable_thinking"],
        chat_template_kwargs=dict(enable_thinking=True, reasoning_effort="xhigh"),
    )
    (tmp_path / "model_settings.json").write_text(json.dumps({"models": {"Qwen4-test": model}}))
    return local_config.load_config(path)


def test_daily_implicit_and_explicit_launchers(daily, monkeypatch):
    commands = []
    monkeypatch.setattr(llm.os, "execv", lambda binary, argv: commands.append(argv))
    llm.main(["serve", "--dry-run"])
    assert commands[-1] == [str(llm.SERVE_SH), "--backend", "omlx", "--dry-run"]
    for selection in (["qwen4", "--backend", "omlx"], ["qwen4-test"]):
        llm.main(["serve", *selection, "--dry-run"])
        assert commands[-1] == [str(llm.SERVE_SH), "--backend", "omlx", "--dry-run"]
    with pytest.raises(SystemExit, match="selector"):
        llm.main(["serve", "wrong-model", "--backend", "omlx", "--dry-run"])
    llm.main(["serve", "--pick", "--dry-run"])
    assert str(llm.MENU_PY) in commands[-1]
    llm.main(["serve", "qwen27", "--backend", "llamacpp", "--dry-run"])
    assert commands[-1][1:4] == ["qwen27", "--backend", "llamacpp"]
    with pytest.raises(SystemExit):
        llm.main(["serve", "qwen4", "--pick"])


def test_daily_catalog_does_not_require_direct_weights(daily, capsys):
    llm.main(["list", "--backend", "omlx"])
    assert "qwen4-test" in capsys.readouterr().out
    llm.main(["models", "inspect", "qwen4", "--backend", "omlx"])
    assert json.loads(capsys.readouterr().out)["context_tokens"] == 196608


def test_work_bench_leaves_existing_session_running(daily, monkeypatch):
    state = llm.serving_lifecycle.PortState(8080, "llama.cpp", (2026,), True, "busy.gguf", True)
    monkeypatch.setattr(llm, "_service_states", lambda config: [state])
    with pytest.raises(SystemExit, match="8080"):
        llm.main(["bench", "work"])
    llm.main(["bench", "work", "--dry-run"])


@pytest.mark.parametrize(
    "change",
    [
        {"max_tokens": 1_000_000},
        {"forced_ct_kwargs": []},
        {"chat_template_kwargs": {}},
        {"model_alias": "other"},
        {"is_default": False},
    ],
)
def test_daily_drift_requires_correction(daily, tmp_path, change):
    path = tmp_path / "model_settings.json"
    saved = json.loads(path.read_text())
    saved["models"]["Qwen4-test"].update(change)
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        daily_model.selected(daily)


def test_daily_uses_existing_pi_key_and_live_budgets(daily, tmp_path):
    agent = tmp_path / "pi"
    agent.mkdir()
    settings = {"compaction": {"reserveTokens": 12345}, "theme": "light"}
    (agent / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="authenticated"):
        pi_config.sync(daily, agent_dir=agent)
    provider = dict(
        apiKey="fake",
        baseUrl="http://127.0.0.1:18333/v1",
        models=[dict(id="qwen4-test", maxTokens=16), dict(id="unrelated")],
    )
    path = agent / "models.json"
    path.write_text(json.dumps({"providers": {"omlx": provider}}))
    pi_config.sync(daily, agent_dir=agent, apply=True)
    after = json.loads(path.read_text())["providers"]["omlx"]
    assert after["apiKey"] == "fake" and after["models"][1] == {"id": "unrelated"}
    assert after["models"][0]["maxTokens"] == 65536
    assert after["models"][0]["contextWindow"] == 196608
    assert json.loads((agent / "settings.json").read_text()) == {
        **settings,
        "defaultProvider": "omlx",
        "defaultModel": "qwen4-test",
        "defaultThinkingLevel": "off",
    }
    assert pi_config.sync(daily, agent_dir=agent) == []


def test_helper_leaves_explicit_dense_model_available(daily, monkeypatch, tmp_path):
    def resolve(selector, backend, registry):
        if backend == "mlx":
            raise SystemExit(1)
        return {"exists": True, "path": str(tmp_path / (selector + ".gguf"))}

    monkeypatch.setattr(qwen_helper.model_registry, "resolve", resolve)
    assert qwen_helper.resolve_route(daily).model == "qwen4.gguf"
    assert qwen_helper.resolve_route(daily, "qwen27").model == "qwen27.gguf"


def test_optional_nemo_catalog(daily, tmp_path, monkeypatch, capsys):
    import shutil
    path = tmp_path / "model_settings.json"
    saved = json.loads(path.read_text())
    saved["models"][daily_model.CATALOG["nemochonk"].artifact] = dict(
        model_alias="nemochonk", skip_vision_encoder=True, mtp_enabled=True,
        max_context_window=65536, max_tokens=8192)
    path.write_text(json.dumps(saved))
    assert daily_model.catalog_entry(daily, "nemochonk") is None
    root = tmp_path / "models" / "org"
    shutil.copytree(root / "Qwen4-test", root / daily_model.CATALOG["nemochonk"].artifact)
    llm.main(["models", "inspect", "nemochonk"])
    assert json.loads(capsys.readouterr().out)["context_tokens"] == 65536
    llm.main(["list", "--backend", "omlx"])
    output = capsys.readouterr().out
    assert "nemochonk" in output and "qwen4-test" in output
    commands = []
    monkeypatch.setattr(llm.os, "execv", lambda binary, argv: commands.append(argv))
    llm.main(["serve", "nemochonk", "--dry-run"])
    assert commands[-1] == [str(llm.SERVE_SH), "--backend", "omlx", "--dry-run"]
    assert daily_model.selected(daily).alias == "qwen4-test"


def test_muse_daily_and_explicit_qwen(daily, tmp_path, capsys, monkeypatch):
    import shutil

    path = tmp_path / "model_settings.json"
    settings = json.loads(path.read_text())["models"]["Qwen4-test"]
    root = tmp_path / "models" / "org"
    models = {}
    for alias in ("muse15", daily_model.QWEN_ALIAS):
        artifact = daily_model.CATALOG[alias].artifact
        shutil.copytree(root / "Qwen4-test", root / artifact)
        models[artifact] = dict(settings, model_alias=alias, is_default=alias == "muse15")
    path.write_text(json.dumps({"models": models}))
    config = tmp_path / "machine.toml"
    config.write_text(config.read_text().replace("qwen4-test", "muse15"))
    daily = local_config.load_config(config)
    assert daily_model.selected(daily).effort == "xhigh"
    llm.main(["list", "--backend", "omlx"])
    listed = capsys.readouterr().out
    assert listed.count("muse15") == 1 and daily_model.QWEN_ALIAS in listed
    llm.main(["models", "inspect", "qwen4", "--backend", "omlx"])
    assert json.loads(capsys.readouterr().out)["model"] == daily_model.QWEN_ALIAS
    commands = []
    monkeypatch.setattr(llm.os, "execv", lambda binary, argv: commands.append(argv))
    llm.main(["serve", "qwen4", "--backend", "omlx", "--dry-run"])
    assert daily_model.QWEN_ALIAS in capsys.readouterr().out
    assert commands[-1] == [str(llm.SERVE_SH), "--backend", "omlx", "--dry-run"]
    assert daily_model.catalog_alias("qwen4", default="muse15") is None
    (tmp_path / "models.json").write_text(json.dumps({"providers": {"omlx": {
        "baseUrl": "http://127.0.0.1:18333/v1", "models": [{"id": daily_model.QWEN_ALIAS}]
    }}}))
    pi_config.sync(daily, agent_dir=tmp_path, apply=True)
    pi = json.loads((tmp_path / "settings.json").read_text())
    assert pi["defaultModel"] == "muse15" and pi["modelThinkingLevels"]["omlx/muse15"] == "xhigh"
    def inputs():
        return json.loads((tmp_path / "models.json").read_text())["providers"]["omlx"]["models"][-1]["input"]
    assert inputs() == ["text"]
    (tmp_path / "extensions").mkdir()
    (tmp_path / "extensions/muse-vision.ts").symlink_to(pi_config.ROOT / "scripts/muse-vision.ts")
    pi_config.sync(daily, agent_dir=tmp_path, apply=True)
    assert inputs() == ["text", "image"]
    models[daily_model.CATALOG["muse15"].artifact]["forced_ct_kwargs"] = []
    path.write_text(json.dumps({"models": models}))
    with pytest.raises(ValueError, match="reasoning"):
        daily_model.selected(daily)
