"""Pi's oMLX catalog registration preserves independent settings for Qwen4."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import daily_model
import local_config
import pi_config


@pytest.fixture
def nemo_pi(tmp_path, monkeypatch):
    monkeypatch.setattr(daily_model, "selected", lambda config: daily_model.DailyModel(
        "qwen4-test", "Qwen4-test", 196608, 65536, "xhigh"
    ))
    monkeypatch.setattr(daily_model, "catalog_entry", lambda config, key: {
        "model": key, "context_tokens": 65536, "max_tokens": 16384
    })
    provider = {
        "api": "openai-completions", "apiKey": "fixture",
        "baseUrl": "http://127.0.0.1:18333/v1",
        "models": [{"id": "qwen4-test"}, {"id": "unrelated"}],
    }
    (tmp_path / "models.json").write_text(json.dumps({"providers": {"omlx": provider}}))
    return local_config.load_config(tmp_path / "missing.toml")


def test_nemo_uses_catalog_budgets_and_its_own_effort(nemo_pi, tmp_path):
    pi_config.sync(nemo_pi, agent_dir=tmp_path, apply=True)
    provider = json.loads((tmp_path / "models.json").read_text())["providers"]["omlx"]
    qwen, unrelated, nemo, muse = provider["models"]
    assert provider["apiKey"] == "fixture"
    assert unrelated == {"id": "unrelated"}
    assert {level for level, value in qwen["thinkingLevelMap"].items() if value} == {"xhigh"}
    assert nemo["id"] == "nemochonk"
    assert nemo["input"] == ["text"]
    assert nemo["contextWindow"] == 65536 and nemo["maxTokens"] == 16384
    assert {level: value for level, value in nemo["thinkingLevelMap"].items() if value} == {
        "max": "max"
    }
    assert "samplingParams" not in nemo
    assert muse["id"] == "muse15" and muse["input"] == ["text"]
    assert {k for k, v in muse["thinkingLevelMap"].items() if v} == {"xhigh"}
    settings_path = tmp_path / "settings.json"
    saved = json.loads(settings_path.read_text())
    assert saved["defaultProvider"] == "omlx" and saved["defaultModel"] == "qwen4-test"
    assert saved["defaultThinkingLevel"] == "off"
    assert saved["modelThinkingLevels"] == {"omlx/nemochonk": "max", "omlx/muse15": "xhigh"}
    assert pi_config.plan(nemo_pi, agent_dir=tmp_path) == []
    saved["modelThinkingLevels"]["omlx/nemochonk"] = "low"
    settings_path.write_text(json.dumps(saved))
    pi_config.sync(nemo_pi, agent_dir=tmp_path, apply=True)
    assert json.loads(settings_path.read_text())["modelThinkingLevels"]["omlx/nemochonk"] == "max"
    assert pi_config.plan(nemo_pi, agent_dir=tmp_path) == []
