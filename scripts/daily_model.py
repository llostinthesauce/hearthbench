"""Read the opted-in oMLX default without copying credentials or sampling policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import model_policy
from model_files import is_complete_mlx


@dataclass(frozen=True)
class DailyModel:
    alias: str
    artifact: str
    context: int
    output: int
    effort: str


def alias(config: dict) -> str:
    return config.get("serving", {}).get("omlx", {}).get("default_model", "")


def selected(config: dict) -> DailyModel | None:
    """Fail visibly on drift. Never substitute another model on the user's port."""
    name = alias(config)
    if not name:
        return None
    base = Path(config["serving"]["omlx"]["base_path"])
    try:
        saved = json.loads((base / "model_settings.json").read_text())["models"]
        defaults = [(key, value) for key, value in saved.items() if value.get("is_default")]
        if len(defaults) != 1 or defaults[0][1].get("model_alias") != name:
            raise ValueError(f"Set {name} as the sole oMLX default and check its alias.")
        artifact, settings = defaults[0]
        if Path(artifact).name != artifact or artifact in ("", ".", ".."):
            raise ValueError("Invalid oMLX artifact name")
        model = json.loads((base / "settings.json").read_text()).get("model", {})
        roots = model.get("model_dirs") or [model.get("model_dir") or base / "models"]
        paths = [
            p
            for root in roots
            for p in Path(root).expanduser().glob("**/" + artifact)
            if p.name == artifact and is_complete_mlx(p)
        ]
        if len(set(paths)) != 1:
            raise ValueError(f"Expected one complete oMLX artifact for {name}.")
        context = settings["max_context_window"]
        output = settings["max_tokens"]
        if type(context) is not int or type(output) is not int or not 0 < output < context:
            raise ValueError("Invalid oMLX context or output allocation.")
        spec = CATALOG.get(name)
        if spec:
            if spec.artifact != artifact or not catalog_entry(config, name):
                raise ValueError(f"Invalid oMLX catalog mapping for {name}.")
            effort = spec.default
        else:
            effort = model_policy.required_reasoning_effort(artifact)
        kwargs = settings.get("chat_template_kwargs") or {}
        if (
            not effort
            or (not spec and model_policy.required_reasoning_effort(name) != effort)
            or kwargs.get("reasoning_effort") != effort
            or kwargs.get("enable_thinking") is not True
            or not {"reasoning_effort", "enable_thinking"}.issubset(settings.get("forced_ct_kwargs") or [])
        ):
            raise ValueError(f"Check the required reasoning settings for {name}.")
        return DailyModel(name, artifact, context, output, effort)
    except (OSError, TypeError, KeyError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("Cannot verify the configured daily model in oMLX settings.") from exc


@dataclass(frozen=True)
class CatalogModel:
    artifact: str
    name: str
    levels: tuple[str, ...]
    default: str
    skip_vision: bool = False


QWEN_ALIAS = "qwen4-35b-oq6e"
CATALOG = {
    QWEN_ALIAS: CatalogModel(
        "Qwen4-35B-A3B-oQ6e-mtp", "Qwen4 35B A3B oQ6e (oMLX)",
        ("xhigh",), "xhigh",
    ),
    "nemochonk": CatalogModel(
        "NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp", "NemoChonk Nano 95B A7B (oQ3e MTP)",
        ("max",), "max", skip_vision=True,
    ),
    "muse15": CatalogModel(
        "Muse-Glimmer-1.5-30B-MLX-4bit", "Muse Glimmer 1.5 30B (MLX 4-bit)",
        ("xhigh",), "xhigh",
    ),
}


def catalog_alias(selector: str | None, *, backend: str | None = None,
                  default: str = "") -> str | None:
    # Only the explicit oMLX backend can redirect a family selector.
    # Keep custom daily Qwen aliases on the existing daily validation path.
    if backend == "omlx" and selector == "qwen4" and default in CATALOG and default != QWEN_ALIAS:
        return QWEN_ALIAS
    return next((key for key, spec in CATALOG.items() if selector in (key, spec.artifact)), None)


def catalog_entry(config: dict, key: str) -> dict | None:
    """Expose only verified local artifacts and their configured input modes."""
    if not alias(config):
        return None
    spec = CATALOG[key]
    base = Path(config["serving"]["omlx"]["base_path"])
    try:
        saved = json.loads((base / "model_settings.json").read_text())["models"]
        entry = saved.get(spec.artifact, {})
        if entry.get("model_alias") != key or entry.get("model_type_override") not in (None, "vlm"):
            return None
        if spec.skip_vision and not entry.get("skip_vision_encoder"):
            return None
        context, output = entry["max_context_window"], entry["max_tokens"]
        if type(context) is not int or type(output) is not int or not 0 < output < context:
            return None
        model = json.loads((base / "settings.json").read_text()).get("model", {})
        roots = model.get("model_dirs") or [model.get("model_dir") or base / "models"]
        paths = {p.resolve() for root in roots
                 for p in Path(root).expanduser().glob("**/" + spec.artifact)
                 if is_complete_mlx(p)}
        if len(paths) != 1 or sum(v.get("model_alias") == key for v in saved.values()) != 1:
            return None
        return dict(backend="omlx", model=key, artifact=spec.artifact, context_tokens=context,
                    max_tokens=output, mtp=entry.get("mtp_enabled", False),
                    pi_input=["text", "image"] if key in (QWEN_ALIAS, "muse15")
                    and not entry.get("skip_vision_encoder") else ["text"],
                    reasoning_effort=spec.default, levels=spec.levels)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None
