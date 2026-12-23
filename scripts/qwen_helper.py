"""Resolve the shared local Qwen route and prepare it for an isolated Pi call."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import local_config
import model_policy
import model_registry
import pi_config
import serving_lifecycle

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Route:
    backend: str
    path: str
    base_url: str
    model: str

    @property
    def port(self) -> int:
        return urlsplit(self.base_url).port


def resolve_route(config: dict, selector: str | None = None) -> Route:
    selector = selector or config.get("serving", {}).get("default_qwen", "qwen27")
    registry = Path(config["models"]["registry"])
    for backend in ("mlx", "llamacpp"):
        try:
            row = model_registry.resolve(selector, backend, registry)
        except SystemExit:
            continue
        if not row["exists"] or not local_config.is_within(Path(row["path"]), config["models"]["root"]):
            continue
        base_url = local_config.endpoint(config, backend)
        parsed = urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path != "/v1"):
            raise ValueError(f"The {backend} endpoint must be an HTTP 127.0.0.1 /v1 endpoint")
        path = str(Path(row["path"]).resolve())
        model = "default_model" if backend == "mlx" else Path(path).name
        return Route(backend, path, base_url, model)
    raise ValueError(f"No complete local model found for {selector!r}. Run `llm list` or `llm models sync`.")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, *args, **kwargs):
        return None


def completion_ready(route: Route, timeout: float) -> bool:
    request = Request(
        f"{route.base_url}/chat/completions",
        data=json.dumps({
            "model": route.model,
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 4,
            **(model_policy.required_reasoning_fields(route.path)
               or {"chat_template_kwargs": {"enable_thinking": False}}),
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as response:
            return bool(json.load(response)["choices"][0]["message"])
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return False


def prepare(route: Route, deadline: float, log_path: Path) -> None:
    """Check model identity before sending even the synthetic readiness prompt."""
    child = None
    if time.monotonic() >= deadline:
        raise TimeoutError("Qwen helper deadline expired before startup")
    if not serving_lifecycle.port_pids(route.port):
        with log_path.open("w") as log:
            child = subprocess.Popen(
                [str(ROOT / "scripts/serve_local.sh"), route.path, str(route.port),
                 "--backend", route.backend, "--host", "127.0.0.1",
                 *([] if model_policy.required_reasoning_effort(route.path) else ["--thinking", "off"])],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"[qwen-helper] requested {route.backend} on :{route.port}; it will remain running (log: {log_path})",
              file=sys.stderr)

    while (remaining := deadline - time.monotonic()) > 0:
        if child is not None and child.poll() is not None:
            raise ValueError(f"The {route.backend} launcher exited with status {child.returncode} before readiness")
        if serving_lifecycle.port_pids(route.port):
            loaded = serving_lifecycle.loaded_model(route.port)
            if loaded is not None and Path(loaded).resolve() != Path(route.path):
                raise ValueError(f"Port {route.port} is serving {Path(loaded).name}, expected {Path(route.path).name}.")
            if loaded is None and child is None:
                raise ValueError(f"Port {route.port} is occupied by a server whose model could not be verified.")
            if loaded is not None and completion_ready(route, min(3, remaining)):
                if serving_lifecycle.loaded_model(route.port) == loaded:
                    return
        time.sleep(min(0.2, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"The {route.backend} server did not answer a completion on :{route.port} before the deadline")


def _write_pi_config(route: Route, config: dict, directory: Path) -> None:
    # A private helper gets exactly one local provider, with the actual server
    # alias. Do not read or overwrite the user's Pi settings or credentials.
    directory.mkdir(mode=0o700)
    provider = pi_config.desired_providers(config)[route.backend]
    provider["models"][0]["id"] = route.model
    (directory / "models.json").write_text(json.dumps({"providers": {route.backend: provider}}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("route", "prepare"))
    parser.add_argument("--model", help="Explicit selector, overriding serving.default_qwen")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--pi-dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare" and not all((args.deadline, args.log, args.pi_dir)):
        parser.error("prepare requires --deadline, --log and --pi-dir")
    os.umask(0o077)
    try:
        config = local_config.load_config()
        route = resolve_route(config, args.model)
        if args.command == "prepare":
            prepare(route, args.deadline, args.log)
            _write_pi_config(route, config, args.pi_dir)
            print(f"{route.backend}\n{route.model}")
        else:
            print(json.dumps(asdict(route)))
    except TimeoutError as exc:
        print(exc, file=sys.stderr)
        return 124
    except (ValueError, OSError, local_config.ConfigError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
