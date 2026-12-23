"""Preview-first Pi alignment; serving policy stays in the core, never Pi."""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import daily_model
import local_config
import model_policy
import model_registry

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/harnesses/pi.models.json"
AGENT_DIR = Path.home() / ".pi/agent"
PROVIDERS = ("llamacpp", "mlx", "lmstudio")
DEFAULTS = {"defaultProvider": "mlx", "defaultModel": "default_model", "defaultThinkingLevel": "off"}
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def _catalog_pi_model(entry: dict, spec: daily_model.CatalogModel) -> dict:
    return {
        "id": entry["model"],
        "name": spec.name,
        "reasoning": True,
        "thinkingLevelMap": {
            level: level if level in spec.levels else None
            for level in THINKING_LEVELS
        },
        "input": entry.get("pi_input", ["text"]),
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": entry["context_tokens"],
        "maxTokens": entry["max_tokens"],
        "compat": {
            "supportsStore": False,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "thinkingFormat": "openai",
            "maxTokensField": "max_tokens",
        },
    }


def _read(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink: {path}")
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read Pi JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def desired_providers(config: dict, template: Path = TEMPLATE) -> dict:
    providers = _read(template).get("providers")
    if not isinstance(providers, dict) or set(providers) != set(PROVIDERS):
        raise ValueError("Pi template must contain exactly the managed local providers")
    for name, provider in providers.items():
        if not isinstance(provider, dict) or not isinstance(provider.get("models"), list) or not provider["models"]:
            raise ValueError(f"Invalid Pi provider template: {name}")
        for model in provider["models"]:
            if not isinstance(model, dict) or not model.get("id"):
                raise ValueError(f"Invalid Pi model template: {name}")
            if "samplingParams" in model or "samplingParamsByThinkingLevel" in model:
                raise ValueError("Pi template must delegate sampling to the server")
        url = local_config.endpoint(config, name)
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or not parsed.port or parsed.username or parsed.password:
            raise ValueError(f"Pi endpoint must be loopback: {name}")
        provider["baseUrl"] = url
    # Pi's generic GGUF profile follows whichever model is on the port. Give
    # it a budget that fits every installed default launch, even before startup.
    registry = Path(config["models"]["registry"])
    rows = model_registry.iter_models(registry, machine_config=config) if registry.is_file() else []
    capacities = [row["ctx_cap"] for row in rows
                  if row["backend"] == "llamacpp" and row["exists"] and row["ctx_cap"] > 0]
    for model in providers["llamacpp"]["models"]:
        if model["id"] == "local-llamacpp":
            model["contextWindow"] = min(model["contextWindow"], min(capacities, default=65536))
            model["maxTokens"] = max(1, min(model["maxTokens"], model["contextWindow"] // 2))
    return providers


def plan(config: dict, *, agent_dir: Path = AGENT_DIR, template: Path = TEMPLATE) -> list[tuple[Path, dict]]:
    """Validate both documents before returning any proposed writes."""
    models_path, settings_path = agent_dir / "models.json", agent_dir / "settings.json"
    models, settings = _read(models_path), _read(settings_path)
    if "providers" in models and not isinstance(models["providers"], dict):
        raise ValueError("Pi models.providers must be an object")
    desired_models = copy.deepcopy(models)
    providers = desired_models.setdefault("providers", {})
    providers.update(desired_providers(config, template))
    # Authentication stays with Pi. Managed aliases inherit their budgets
    # from the matching local catalog.
    daily = daily_model.selected(config)
    defaults = dict(DEFAULTS)
    omlx = providers.get("omlx")
    if isinstance(omlx, dict) and isinstance(omlx.get("models"), list):
        url = urlparse(omlx.get("baseUrl", ""))
        if url.scheme in {"http", "https"} and url.hostname in {"127.0.0.1", "localhost", "::1"}:
            for model in omlx["models"]:
                if not isinstance(model, dict):
                    raise ValueError("Invalid Pi oMLX model entry")
                effort = model_policy.required_reasoning_effort(model.get("id", ""))
                if effort:
                    model["reasoning"] = True
                    model["thinkingLevelMap"] = {
                        level: effort if level == effort else None for level in THINKING_LEVELS
                    }
                    model["compat"] = {**model.get("compat", {}),
                                       "supportsReasoningEffort": True, "thinkingFormat": "qwen"}
                    # The former off preset also sent reasoning_effort=off.
                    presets = model.get("samplingParamsByThinkingLevel")
                    if isinstance(presets, dict):
                        presets.pop("off", None)
                        if not presets:
                            del model["samplingParamsByThinkingLevel"]
                    if daily and model["id"] == daily.alias:
                        if omlx["baseUrl"].rstrip("/") != local_config.endpoint(config, "omlx"):
                            raise ValueError("Daily Pi provider must use the configured oMLX endpoint")
                        model.update(contextWindow=daily.context, maxTokens=daily.output)
                        defaults.update(defaultProvider="omlx", defaultModel=daily.alias)
    for alias, spec in daily_model.CATALOG.items():
        # Qwen's existing Pi entry uses its own thinking format and vision.
        if alias == daily_model.QWEN_ALIAS:
            continue
        entry = daily_model.catalog_entry(config, alias)
        if not entry:
            continue
        if not isinstance(omlx, dict) or not isinstance(omlx.get("models"), list):
            raise ValueError("Configure the authenticated local oMLX provider in Pi before adding local models")
        if omlx.get("baseUrl", "").rstrip("/") != local_config.endpoint(config, "omlx"):
            raise ValueError("Catalog Pi provider must use the configured oMLX endpoint")
        if omlx.get("api", "openai-completions") != "openai-completions":
            raise ValueError("oMLX in Pi requires the OpenAI Completions API")
        if alias == "muse15" and (agent_dir / "extensions/muse-vision.ts").resolve() != (
            ROOT / "scripts/muse-vision.ts"
        ).resolve():
            entry = {**entry, "pi_input": ["text"]}
        others = [model for model in omlx["models"] if model.get("id") != entry["model"]]
        omlx["models"] = [*others, _catalog_pi_model(entry, spec)]
        if daily and daily.alias == alias:
            defaults.update(defaultProvider="omlx", defaultModel=alias)
        stored = defaults.get("modelThinkingLevels", settings.get("modelThinkingLevels", {}))
        if not isinstance(stored, dict):
            raise ValueError("Pi settings.modelThinkingLevels must be an object")
        key = f"omlx/{entry['model']}"
        if stored.get(key) not in spec.levels:
            defaults["modelThinkingLevels"] = {**stored, key: spec.default}
    if daily and defaults["defaultProvider"] != "omlx":
        raise ValueError("Configure the authenticated local oMLX alias in Pi before selecting it as default")
    # Pi dynamically reduces maxTokens near the end of the window. Preserve
    # its compaction policy and leave the global effort alone for other models.
    desired_settings = {**settings, **defaults}
    return [(path, desired) for path, current, desired in (
        (models_path, models, desired_models), (settings_path, settings, desired_settings)
    ) if current != desired]


def sync(config: dict, *, agent_dir: Path = AGENT_DIR, template: Path = TEMPLATE, apply: bool = False) -> list[str]:
    changes = plan(config, agent_dir=agent_dir, template=template)
    if not apply:
        return [str(path) for path, _ in changes]
    # Take all backups before touching either live document. Atomic replacement
    # is per file; this deliberately does not promise a two-file transaction.
    backups = {}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for path, _ in changes:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backup = path.with_name(f"{path.name}.backup-{stamp}")
            shutil.copy2(path, backup)
            backups[path] = backup
    for path, desired in changes:
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(desired, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            if path.exists():
                os.chmod(temporary, path.stat().st_mode & 0o777)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return [f"{path}" + (f" (backup {backups[path]})" if path in backups else "") for path, _ in changes]
