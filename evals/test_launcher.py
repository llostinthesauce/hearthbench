"""Launcher integration tests for current flags, configured ports, and secrets."""
from __future__ import annotations

import json
import os
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import llama_serve_menu as menu


def test_menu_rows_filters_unavailable_models(monkeypatch):
    variants = [
        {"family_id": "present", "backend": "mlx", "exists": True, "quant": "4bit", "name": "present-4bit", "path": "/models/present"},
        {"family_id": "absent", "backend": "mlx", "exists": False, "quant": "4bit", "name": "absent-4bit", "path": "/models/absent"},
    ]
    monkeypatch.setattr(menu.model_registry, "iter_models", lambda _path: variants)
    rows = menu._rows({"models": {"registry": "/unused"}})
    family_ids = [r["family_id"] for r in rows]
    assert "present" in family_ids
    assert "absent" not in family_ids


def test_menu_excludes_omlx_from_backends(monkeypatch):
    monkeypatch.setattr(menu.model_registry, "resolve", lambda selector, backend, registry: {"exists": True})
    backends = menu._supported_backends("fixture", {"models": {"registry": "/unused"}})
    assert "omlx" not in backends


def test_omlx_catalog_launcher_uses_bundle_and_process_only_port(tmp_path):
    binary = tmp_path / "oMLX Example.app" / "omlx-cli"
    binary.parent.mkdir()
    binary.touch(mode=0o700)
    base = tmp_path / "omlx data"
    base.mkdir()
    settings = base / "settings.json"
    settings.write_text('{"auth":{"api_key":"private-sample-key"}}')
    config = tmp_path / "local.toml"
    config.write_text(f'[serving.omlx]\nbinary = "{binary}"\nbase_path = "{base}"\n')
    env = {**os.environ, "LOCAL_AI_CONFIG": str(config)}
    argv = ["bash", str(ROOT / "scripts/serve_local.sh"), "--backend", "omlx"]
    result = subprocess.run([*argv, "18334", "--dry-run"], env=env, check=True, capture_output=True, text=True)
    command = shlex.split(result.stdout)
    assert "OMLX_PORT=18334" in command and "OMLX_HOST=127.0.0.1" in command
    assert command[-4:] == [str(binary), "serve", "--base-path", str(base)]
    assert "--port" not in command and "private-sample-key" not in result.stdout
    invalid = subprocess.run([*argv, "--host", "0.0.0.0", "--dry-run"], env=env, capture_output=True, text=True)
    assert invalid.returncode and "requires 127.0.0.1" in invalid.stderr


def test_launcher_reads_relative_config_from_callers_directory(tmp_path):
    binary = tmp_path / "omlx-cli"
    binary.touch(mode=0o700)
    base = tmp_path / "settings"
    base.mkdir()
    (base / "settings.json").write_text("{}")
    config = tmp_path / "custom config.toml"
    config.write_text(f'[serving.omlx]\nbinary = "{binary}"\nbase_path = "{base}"\n')
    result = subprocess.run(
        [str(ROOT / "scripts/serve_local.sh"), "--backend", "omlx", "--dry-run"],
        cwd=tmp_path, env={**os.environ, "LOCAL_AI_CONFIG": config.name},
        capture_output=True, text=True, check=True,
    )
    assert shlex.split(result.stdout)[-4:] == [str(binary), "serve", "--base-path", str(base)]


def test_llamacpp_dry_run_uses_load_mode_not_deprecated_flags(tmp_path):
    model_root = tmp_path / "models"
    model = model_root / "org" / "fixture" / "fixture.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"GGUF" + b"x" * (1024 * 1024))
    registry = tmp_path / "models.local.json"
    registry.write_text(json.dumps({
        "_schema_version": 2,
        "model_families": [{
            "id": "fixture",
            "name": "Fixture",
            "family": "fixture",
            "ctx_cap": 4096,
            "gguf": [{"path": str(model), "quant": "Q4_K_M"}],
            "mlx": [],
        }],
    }))
    config = tmp_path / "local.toml"
    config.write_text(f'''\n[models]\nroot = "{model_root}"\nregistry = "{registry}"\n''')
    env = os.environ.copy()
    env["LOCAL_AI_CONFIG"] = str(config)

    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_local.sh"), "fixture", "--dry-run"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--load-mode mlock" in result.stdout
    assert "--mlock" not in result.stdout
    assert "--no-mmap" not in result.stdout


def test_qwen4_uses_local_runtime_and_context_for_alias_and_exact_path(tmp_path, monkeypatch):
    from model_policy import pinned_chat_template

    model_root = tmp_path / "models"
    model = model_root / "ggml-org" / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-Q4_K_M.gguf"
    model.parent.mkdir(parents=True)
    key = b"tokenizer.chat_template"
    template = b"{{ reasoning_effort }} {{ messages[0].content }}"
    metadata = (b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, len(key)) + key
                + struct.pack("<IQ", 8, len(template)) + template)
    model.write_bytes(metadata.ljust(1024 * 1024, b"\0"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    registry = tmp_path / "models.local.json"
    assert subprocess.run(
        [sys.executable, "scripts/discover_models.py", "--roots", str(model_root),
         "--write", str(registry)],
        cwd=ROOT, capture_output=True,
    ).returncode == 0
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    config = tmp_path / "local.toml"
    config.write_text(f'''
[models]
root = "{model_root}"
registry = "{registry}"

[serving.llamacpp.models.qwen4_35b_moe]
binary = "{binary}"
context_tokens = 24576
''')
    env = {**os.environ, "LOCAL_AI_CONFIG": str(config)}
    resolved = subprocess.check_output(
        [sys.executable, "scripts/model_registry.py", "--config", str(registry),
         "resolve", "qwen4", "--backend", "llamacpp", "--format", "json"],
        cwd=ROOT, env=env, text=True,
    )
    metadata = json.loads(resolved)
    assert metadata["ctx_cap"] == 24576
    assert metadata["benchmark_context_source"] == "local_serving_config"
    assert metadata["reasoning_effort"] == "xhigh"
    assert metadata["enable_thinking"] is True
    for selector, extra, context in (
        ("qwen4", [], "24576"),
        (str(model), ["--ctx", "40960", "--thinking", "off", "--reasoning-effort", "low"], "40960"),
    ):
        result = subprocess.run(
            ["bash", "scripts/serve_local.sh", selector, "--dry-run", *extra],
            cwd=ROOT, env=env, text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        command = shlex.split(result.stdout.split("DRY RUN: ", 1)[1])
        assert command[0] == str(binary)
        assert command[command.index("-c") + 1] == context
        assert command[command.index("--alias") + 1] == model.name
        assert command[command.index("--reasoning") + 1] == "on"
        assert command[command.index("--reasoning-effort") + 1] == "xhigh"
        assert "--reasoning-budget" not in command
        assert command[command.index("--presence-penalty") + 1] == "0.0"
        assert command[command.index("--temp") + 1] == "1.0"
        assert command[command.index("--top-p") + 1] == "0.95"
        assert "--chat-template" not in command
        pinned = Path(command[command.index("--chat-template-file") + 1])
        assert not pinned.exists()
    assert pinned_chat_template(model, "xhigh") == pinned
    data = pinned.read_bytes()
    assert data.endswith(template)
    assert b'set reasoning_effort = "xhigh"' in data and b"set enable_thinking = true" in data


def test_qwen_dry_runs_set_stable_reasoning_defaults_and_api_alias(tmp_path):
    model_root = tmp_path / "models"
    gguf = model_root / "org" / "qwen" / "qwen.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"GGUF" + b"x" * (1024 * 1024))
    mlx = model_root / "org" / "qwen-mlx"
    mlx.mkdir(parents=True)
    (mlx / "config.json").write_text("{}")
    (mlx / "tokenizer.json").write_text("{}")
    header = b'{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    prefix = len(header).to_bytes(8, "little") + header
    (mlx / "model.safetensors").write_bytes(
        prefix + b"\0" * (1024 * 1024 - len(prefix))
    )
    registry = tmp_path / "models.local.json"
    registry.write_text(json.dumps({
        "_schema_version": 2,
        "model_families": [{
            "id": "qwen",
            "name": "Qwen",
            "family": "qwen3",
            "ctx_cap": 4096,
            "enable_thinking": False,
            "reasoning_effort": "medium",
            "reasoning_budget": 4096,
            "gguf": [{"path": str(gguf), "quant": "Q4_K_M"}],
            "mlx": [{"repo": str(mlx), "quant": "4bit"}],
        }],
    }))
    config = tmp_path / "local.toml"
    config.write_text(f'''\n[models]\nroot = "{model_root}"\nregistry = "{registry}"\n''')
    env = {**os.environ, "LOCAL_AI_CONFIG": str(config)}

    llama = subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_local.sh"), "qwen", "--backend", "llamacpp", "--dry-run"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )
    mlx_result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_local.sh"), "qwen", "--backend", "mlx", "--dry-run"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )

    assert llama.returncode == 0, llama.stderr
    assert "--alias qwen.gguf" in llama.stdout
    assert "--reasoning-effort medium" in llama.stdout
    assert "--reasoning-budget 4096" in llama.stdout
    assert "--reasoning off" in llama.stdout
    assert mlx_result.returncode == 0, mlx_result.stderr
    assert "--chat-template-args" in mlx_result.stdout
    assert "reasoning_effort" in mlx_result.stdout
    assert "medium" in mlx_result.stdout
    assert "enable_thinking" in mlx_result.stdout
    assert "false" in mlx_result.stdout


def test_serve_script_does_not_shell_eval_user_model_selector():
    source = (ROOT / "scripts" / "serve_local.sh").read_text()

    assert 'eval echo "$MODEL_ARG"' not in source


@pytest.mark.parametrize("thinking,enabled", [(None, False), ("off", False), ("on", True)])
def test_gemma26_mlx_template_default_and_override(tmp_path, thinking, enabled):
    """Gemma's boolean switch must work without inventing a Qwen effort."""
    import shlex

    model_root = tmp_path / "models"
    model = model_root / "org" / "gemma-4-26B-A4B-it-qat-6bit"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type":"gemma4"}')
    (model / "tokenizer.json").write_text("{}")
    header = b'{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    prefix = len(header).to_bytes(8, "little") + header
    (model / "model.safetensors").write_bytes(prefix + b"\0" * (1024 * 1024 - len(prefix)))
    registry = tmp_path / "models.local.json"
    registry.write_text(json.dumps({"_schema_version": 2, "model_families": [{
        "id": "fixture", "family": "gemma4", "mlx": [{"repo": str(model), "quant": "4bit"}],
        "gguf": [],
    }]}))
    config = tmp_path / "local.toml"
    config.write_text(f'[models]\nroot = "{model_root}"\nregistry = "{registry}"\n')
    flags = ["--thinking", thinking] if thinking else []
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/serve_local.sh"), str(model), "--backend", "mlx",
         *flags, "--dry-run"],
        cwd=ROOT, env={**os.environ, "LOCAL_AI_CONFIG": str(config)},
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.split("DRY RUN: ", 1)[1])
    assert "--chat-template-args" in command
    kwargs = json.loads(command[command.index("--chat-template-args") + 1])
    assert kwargs == {"enable_thinking": enabled}


def test_menu_keeps_each_quantization_selectable(monkeypatch):
    variants = [
        {"family_id": "qwen", "backend": "mlx", "exists": True,
         "quant": quant, "name": f"qwen-{quant}", "path": f"/models/qwen-{quant}"}
        for quant in ("4bit", "8bit")
    ]
    monkeypatch.setattr(menu.model_registry, "iter_models", lambda _path: variants)
    monkeypatch.setattr(menu, "_choose", lambda rows, _title, _label: rows[1])

    assert menu._choose_variant("qwen", "mlx-kv", {"models": {"registry": "/unused"}}) == "/models/qwen-8bit"


def test_explicit_model_path_cannot_bypass_canonical_storage(tmp_path):
    model = tmp_path / "outside.gguf"
    model.write_bytes(b"GGUF" + b"x" * (1024 * 1024))
    root = tmp_path / "canonical"
    root.mkdir()
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"_schema_version": 2, "model_families": []}))
    config = tmp_path / "local.toml"
    config.write_text(f'[models]\nroot = "{root}"\nregistry = "{registry}"\n')

    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_local.sh"), str(model), "--dry-run"],
        env={**os.environ, "LOCAL_AI_CONFIG": str(config)}, cwd=ROOT,
        capture_output=True, text=True, timeout=15,
    )

    assert result.returncode != 0
    assert "configured LM Studio root" in result.stderr


_SLOW_TO_EXIT_LISTENER = """
import signal, socket, sys, time
sock = socket.socket()
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind(("127.0.0.1", 0))
sock.listen()
print(sock.getsockname()[1], flush=True)
def _linger(*_):
    time.sleep(1.5)   # an MLX server releasing Metal buffers
    sys.exit(0)
signal.signal(signal.SIGTERM, _linger)
while True:
    time.sleep(0.1)
"""


def test_picker_waits_for_the_port_to_free_before_launching(monkeypatch):
    """The replacement server must not race the old one for its port.

    MLX servers take seconds to exit after SIGTERM. Sending the signal and
    exec'ing the launcher straight away left the new server to fail its bind
    against a process that was still shutting down.
    """
    import serving_lifecycle

    listener = subprocess.Popen(
        [sys.executable, "-c", _SLOW_TO_EXIT_LISTENER], stdout=subprocess.PIPE, text=True,
    )
    try:
        port = int(listener.stdout.readline())
        for _ in range(50):
            if serving_lifecycle.port_pids(port):
                break
            time.sleep(0.1)
        # The picker delegates replacement after validation to the launcher.
        forwarded = []
        monkeypatch.setattr(menu.os, "execv", lambda _path, argv: forwarded.extend(argv))
        menu._launch("fixture", "llamacpp", str(port), None, False, True)
        assert "--replace-managed" in forwarded
        # A real unrelated listener must survive both explicit and bulk stop.
        assert not serving_lifecycle.stop(port)[0]
        assert listener.poll() is None
        # Model a verified managed server for this test's own slow process.
        launch = serving_lifecycle.Launch("llamacpp", port, (sys.executable,), {})
        owner = serving_lifecycle.Listener(serving_lifecycle.psutil.Process(listener.pid), launch)
        monkeypatch.setattr(serving_lifecycle, "_listener",
                            lambda pid, _port: owner if pid == listener.pid else None)
        held_at_exec = []
        monkeypatch.setattr(serving_lifecycle.os, "execvpe",
                            lambda *_args: held_at_exec.append(serving_lifecycle.port_pids(port)))
        serving_lifecycle.launch_on_port(launch, lmstudio_port=1234, replace_current=True)
        assert held_at_exec == [()]
    finally:
        listener.kill()
        listener.wait(timeout=5)


@pytest.mark.parametrize("selector,relative", [
    ("qwen27", "bartowski/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q5_K_M.gguf"),
    ("qwen27", "bartowski/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q5_K_M.gguf"),
])
def test_qwen38_27b_uses_native_context_by_default(tmp_path, selector, relative):
    """Historical local recommendations are advisory, not serving caps."""
    import discover_models

    model_root = tmp_path / "models"
    gguf = model_root / relative
    gguf.parent.mkdir(parents=True)
    key = b"tokenizer.chat_template"
    template = b"{{ reasoning_effort }}"
    metadata = (b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, len(key)) + key
                + struct.pack("<IQ", 8, len(template)) + template)
    gguf.write_bytes(metadata.ljust(1024 * 1024, b"\0"))
    registry = tmp_path / "models.local.json"
    registry.write_text(json.dumps(discover_models.discover(
        [model_root], ROOT / "configs" / "model_catalog.json", include_unmatched=True,
    )))
    config = tmp_path / "local.toml"
    config.write_text(f'[models]\nroot = "{model_root}"\nregistry = "{registry}"\n')

    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "serve_local.sh"), selector,
         "--backend", "llamacpp", "--dry-run", "--thinking", "off", "--reasoning-effort", "medium"],
        env={**os.environ, "LOCAL_AI_CONFIG": str(config)},
        capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    command = next(line for line in result.stdout.splitlines() if line.startswith("DRY RUN:"))
    assert " -c 0 " in command
    if "Qwen3.8" in relative:
        assert "--reasoning on --reasoning-effort xhigh --chat-template-file" in command
        assert "--reasoning-budget" not in command
        assert "--repeat-last-n 2048" in command
    else:
        assert "--reasoning off --reasoning-effort medium --reasoning-budget 4096" in command


def test_llamacpp_default_has_one_full_context_slot(tmp_path):
    model_root = tmp_path / 'models'
    model_root.mkdir()
    model = model_root / 'fixture.gguf'
    model.write_bytes(b'GGUF' + b'x' * (1024 * 1024))
    registry = tmp_path / 'models.json'
    registry.write_text(json.dumps({'_schema_version': 2, 'model_families': []}))
    config = tmp_path / 'local.toml'
    config.write_text(f'[models]\nroot = "{model_root}"\nregistry = "{registry}"\n')
    result = subprocess.run(['bash', str(ROOT/'scripts/serve_local.sh'), str(model), '--dry-run'],
                            env={**os.environ, 'LOCAL_AI_CONFIG': str(config)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    import shlex
    args = shlex.split(result.stdout.split('DRY RUN:')[1])
    assert args[args.index('-np') + 1] == '1'
    assert args[args.index('--alias') + 1] == 'fixture.gguf'
    assert args[args.index('--min-p') + 1] == '0.0'


def test_explicit_embedding_mode_uses_embedding_endpoint_and_last_pooling(tmp_path):
    model_root = tmp_path / 'models'
    model_root.mkdir()
    model = model_root / 'Qwen3-Embedding-8B-Q8_0.gguf'
    model.write_bytes(b'GGUF' + b'x' * (1024 * 1024))
    registry = tmp_path / 'models.json'
    registry.write_text(json.dumps({'_schema_version': 2, 'model_families': []}))
    config = tmp_path / 'local.toml'
    config.write_text(f'[models]\nroot = "{model_root}"\nregistry = "{registry}"\n')
    result = subprocess.run(['bash', str(ROOT/'scripts/serve_local.sh'), str(model), '--embedding', '--dry-run'],
                            env={**os.environ, 'LOCAL_AI_CONFIG': str(config)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    import shlex
    args = shlex.split(result.stdout.split('DRY RUN:')[1])
    assert '--embedding' in args
    assert args[args.index('--pooling') + 1] == 'last'
    assert args[args.index('-c') + 1] == '0'
    assert '--mmproj' not in args
