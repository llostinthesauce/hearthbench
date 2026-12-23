"""The optional machine-local catalog layered over the shipped one."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import discover_models
import model_policy
import model_registry


def _gguf(root: Path, name: str) -> Path:
    path = root / "example-org" / name.removesuffix(".gguf") / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"GGUF" + b"x" * (1024 * 1024))
    return path


@pytest.fixture
def local_catalog(tmp_path, monkeypatch):
    path = tmp_path / "model_catalog.local.json"
    path.write_text(json.dumps({
        "_schema_version": 1,
        "model_families": [{
            "id": "my_finetune", "name": "My fine-tune", "family": "qwen3", "aliases": ["mine"],
            "gguf_patterns": [r"Qwen3\.8-27B-MyTune[^/]*\.gguf$"], "sampling_recipe": "mine_card",
        }],
        "sampling_recipes": {"mine_card": {"source": "local", "sampling": {"temperature": 0.33}}},
    }))
    monkeypatch.setattr(model_policy, "LOCAL_CATALOG", path)
    return path


def test_local_family_wins_over_the_stock_family_and_brings_its_alias(tmp_path, local_catalog):
    root = tmp_path / "models"
    tuned, stock = _gguf(root, "Qwen3.8-27B-MyTune-Q4_K_M.gguf"), _gguf(root, "Qwen3.8-27B-Q5_K_M.gguf")
    registry = tmp_path / "models.local.json"
    registry.write_text(json.dumps(
        discover_models.discover([root], discover_models.DEFAULT_CATALOG, include_unmatched=True)))

    assert model_registry.resolve("mine", "llamacpp", registry)["path"] == str(tuned)
    assert model_registry.resolve("qwen27", "llamacpp", registry)["path"] == str(stock)
    assert model_policy.resolve_policy(tuned)["sampling"]["temperature"] == 0.33


def test_shipped_catalog_stands_alone_without_a_local_file(tmp_path, monkeypatch):
    monkeypatch.setattr(model_policy, "LOCAL_CATALOG", tmp_path / "absent.json")
    assert model_policy.load_catalog() == json.loads(model_policy.CATALOG.read_text())


@pytest.mark.parametrize("content", ["{not json", "[]", '{"_schema_version": 2}'])
def test_a_broken_local_catalog_is_an_error_not_a_silent_fallback(local_catalog, content):
    local_catalog.write_text(content)
    with pytest.raises(ValueError, match="model_catalog.local.json"):
        model_policy.load_catalog()
