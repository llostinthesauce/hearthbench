#!/usr/bin/env python3
"""Start, inspect, and stop local model servers — one implementation.

The web GUI, CLI, and picker share the same server inspection and stop logic.

The launcher resolves and validates server commands. This module owns port
management and replays the validated command when restarting a server.
"""
from __future__ import annotations

import json
import os
import sys
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import psutil

# The endpoints this machine serves on. Kept in step with configs/local.toml.
ROOT = Path(__file__).resolve().parents[1]
LAUNCH_MARKER = "LOCAL_AI_MANAGED_LAUNCH"
SERVER_ENV = {
    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OMLX_HOST", "OMLX_PORT",
    "MLX_REPETITION_PENALTY", "MLX_PRESENCE_PENALTY",
    "MLX_REPETITION_CONTEXT_SIZE", "MLX_PRESENCE_CONTEXT_SIZE",
}

DEFAULT_PORTS: tuple[tuple[int, str], ...] = (
    (8080, "llama.cpp"),
    (8085, "direct MLX"),
    (1234, "LM Studio"),
)


@dataclass(frozen=True)
class PortState:
    port: int
    label: str
    pids: tuple[int, ...]
    up: bool
    model: str | None
    managed: bool = False
    loaded_count: int | None = None

    @property
    def listening(self) -> bool:
        return bool(self.pids)

    @property
    def owned(self) -> bool:
        """True when a process we could stop is listening here.

        LM Studio listens on 1234 but is managed by its own app; reporting it
        as ours would invite `llm stop --all` to kill something the owner did
        not start from here.
        """
        return self.listening and self.managed and self.port != 1234 and self.label != "LM Studio"


def port_pids(port: int) -> tuple[int, ...]:
    """PIDs LISTENing on `port`, newest last. Empty when nothing is bound."""
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ()
    pids: list[int] = []
    for line in out.split():
        try:
            pids.append(int(line))
        except ValueError:
            continue
    return tuple(pids)


def reachable(port: int, timeout: float = 2.0) -> bool:
    """Whether the server answers HTTP at all.

    A listening socket is not readiness and neither is this: `/v1/models` can
    answer while weights are still loading. Only a real completion proves
    readiness. This distinguishes "bound the port" from "answering".
    """
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False
    return True


@dataclass(frozen=True)
class Launch:
    backend: str
    port: int
    argv: tuple[str, ...]
    env: dict[str, str]

    @property
    def model(self) -> str | None:
        if not self.argv or self.backend == "omlx":
            return None
        return flag_value(self.argv, "-m" if self.backend == "llamacpp" else "--model")


def flag_value(argv: tuple[str, ...], flag: str) -> str | None:
    if flag in argv:
        index = argv.index(flag) + 1
        if index < len(argv):
            return argv[index]
    return None


@dataclass(frozen=True)
class Listener:
    process: psutil.Process
    launch: Launch


def _recorded_launch(env: dict[str, str], port: int, pid: int) -> Launch | None:
    try:
        root, recorded_pid, backend, recorded_port, argv, server_env = json.loads(env[LAUNCH_MARKER])
        if (root != str(ROOT) or recorded_pid != pid or recorded_port != port
                or backend not in ("llamacpp", "mlx", "mlx-kv", "mlx-vlm", "omlx")
                or not isinstance(argv, list) or not argv
                or not all(isinstance(arg, str) for arg in argv)
                or not isinstance(server_env, dict) or not server_env.keys() <= SERVER_ENV
                or not all(isinstance(value, str) for value in server_env.values())):
            return None
    except (KeyError, ValueError, TypeError):
        return None
    return Launch(backend, port, tuple(argv), server_env)


def _legacy_launch(argv: tuple[str, ...], env: dict[str, str], port: int) -> Launch | None:
    # Legacy launches have no marker. Require the core working directory
    # (checked by the caller) plus the canonical command shape for that server.
    if not argv:
        return None
    server_env = {key: env[key] for key in SERVER_ENV if key in env}
    omlx_cli = Path(argv[0]).name == "omlx-cli" and argv[1:3] == ("serve", "--base-path")
    omlx_module = argv[1:4] == ("-m", "omlx.cli", "serve")
    if argv == ("omlx-server",) or omlx_cli or omlx_module:
        if server_env.get("OMLX_PORT") == str(port):
            # A setproctitle process may have lost its original command.
            return Launch("omlx", port, argv if omlx_cli else (), server_env)
        return None
    argv_port = flag_value(argv, "--port")
    if argv_port is None or not argv_port.isdecimal() or int(argv_port) != port:
        return None
    if (Path(argv[0]).name == "llama-server" and flag_value(argv, "-m")
            and flag_value(argv, "--alias") and flag_value(argv, "-np") == "1"
            and flag_value(argv, "-ngl") == "all" and flag_value(argv, "-fa")
            and flag_value(argv, "-ctk") and flag_value(argv, "-ctv")):
        return Launch("llamacpp", port, argv, server_env)
    if not flag_value(argv, "--model") or env.get("HF_HUB_OFFLINE") != "1":
        return None
    # The MLX entry point can appear as a script argument after its interpreter.
    entry_points = {
        ".venv/bin/mlx_lm.server": "mlx",
        "scripts/mlx_server_guard.py": "mlx",
        "scripts/mlx_vlm_server.py": "mlx-kv" if "--kv-bits" in argv else "mlx-vlm",
    }
    for index, arg in enumerate(argv[:2]):
        # Relative paths belong to the listener's verified core directory.
        path = (ROOT / arg).resolve()
        for entry, backend in entry_points.items():
            if path != (ROOT / entry).resolve():
                continue
            # macOS can report the framework executable for a venv Python.
            # Use the core's entry point to keep its installed dependencies.
            invocation = (entry,) if entry.endswith(".server") else (".venv/bin/python3", entry)
            return Launch(backend, port, invocation + argv[index + 1:], server_env)
    return None


def _omlx_identity(port: int) -> Path:
    return Path.home() / ".cache" / "local-ai" / f"omlx-{port}.json"


def _retitled_omlx(process, port: int) -> Launch | None:
    # setproctitle can erase both argv and the environment on macOS.
    # Only recover ownership for the exact process launched from this repo.
    try:
        identity = json.loads(_omlx_identity(port).read_text())
        if identity == [str(ROOT), port, process.pid, process.create_time()]:
            return Launch("omlx", port, (), {"OMLX_PORT": str(port)})
    except (OSError, ValueError):
        pass
    return None


def _listener(pid: int, port: int) -> Listener | None:
    try:
        process = psutil.Process(pid)
        if Path(process.cwd()).resolve() != ROOT:
            return None
        env = process.environ()
        launch = _recorded_launch(env, port, pid)
        if launch is None:
            argv = tuple(process.cmdline())
            launch = _legacy_launch(argv, env, port)
            if launch is None and argv[:1] == ("omlx-server",) and not any(argv[1:]):
                launch = _retitled_omlx(process, port)
        if launch is not None and process.is_running():
            return Listener(process, launch)
    except (OSError, psutil.Error):
        pass
    return None


def managed_listeners(port: int, pids: tuple[int, ...], *,
                      require_omlx: bool | None = None) -> list[Listener]:
    if port == 1234:
        return []
    listeners = []
    for pid in pids:
        listener = _listener(pid, port)
        if listener is None:
            return []
        if require_omlx is not None and (listener.launch.backend == "omlx") != require_omlx:
            return []
        listeners.append(listener)
    return listeners


def _omlx_health(port: int, pids: tuple[int, ...]) -> tuple[bool, int | None]:
    """The authenticated catalog also lists unloaded models. Health has the load count."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            body = json.load(response)
    except (OSError, ValueError):
        return False, None
    if not isinstance(body, dict) or body.get("pid") not in pids or body.get("status") != "healthy":
        return False, None
    pool = body.get("engine_pool")
    count = pool.get("loaded_count") if isinstance(pool, dict) else None
    return True, count if type(count) is int else None


def loaded_model(port: int) -> str | None:
    """Return the managed model from process identity and its launch arguments."""
    listeners = managed_listeners(port, port_pids(port))
    return listeners[0].launch.model if len(listeners) == 1 else None


def probe(port: int, timeout: float = 2.0) -> tuple[bool, str | None]:
    """(reachable, loaded model). Kept for callers that want both at once."""
    return reachable(port, timeout=timeout), loaded_model(port)


def inspect(ports: tuple[tuple[int, str], ...] = DEFAULT_PORTS, *,
            omlx_port: int | None = None) -> list[PortState]:
    states: list[PortState] = []
    for port, label in ports:
        pids = port_pids(port)
        listeners = [] if label == "LM Studio" else managed_listeners(
            port, pids, require_omlx=True if port == omlx_port else None,
        )
        if listeners and listeners[0].launch.backend == "omlx":
            up, count = _omlx_health(port, pids)
            states.append(PortState(port, label, pids, up, None, True, count))
            continue
        up = reachable(port) if pids and (listeners or label == "LM Studio") else False
        model = listeners[0].launch.model if len(listeners) == 1 else None
        states.append(PortState(port, label, pids, up, model, bool(listeners)))
    return states


def stop(port: int, timeout: float = 12.0, *, require_omlx: bool | None = None,
         expected: tuple[Listener, ...] | None = None) -> tuple[bool, str]:
    """Stop verified local servers on a port and wait for the port to free."""
    pids = port_pids(port)
    if not pids:
        return True, f"nothing listening on {port}"
    listeners = managed_listeners(port, pids, require_omlx=require_omlx)
    if not listeners:
        scope = " for this backend" if require_omlx is not None else ""
        return False, f"port {port} is held by an unmanaged process{scope}"
    if expected is not None and tuple(listeners) != expected:
        return False, f"the managed listener changed on port {port}; retry the command"

    def signal(*, force: bool = False) -> None:
        bound = set(port_pids(port))
        for listener in listeners:
            process = listener.process
            if process.pid in bound and process.is_running():
                try:
                    process.kill() if force else process.terminate()
                except psutil.NoSuchProcess:
                    continue
    try:
        signal()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = port_pids(port)
            if not current:
                return True, f"stopped {port} (pid {', '.join(map(str, pids))})"
            if not set(current).intersection(pids):
                return False, f"a different process acquired port {port}"
            time.sleep(0.25)
        signal(force=True)
        deadline = time.monotonic() + 2
        while port_pids(port) and time.monotonic() < deadline:
            time.sleep(0.1)
    except psutil.AccessDenied:
        return False, f"permission denied stopping the managed server on {port}"
    if remaining := port_pids(port):
        return False, f"port {port} still held by pid {', '.join(map(str, remaining))}"
    return True, f"force-stopped {port}"


def launch_on_port(launch: Launch, *, lmstudio_port: int, replace_current: bool = False,
                   expected: tuple[Listener, ...] | None = None) -> None:
    if launch.port in (1234, lmstudio_port):
        raise SystemExit(f"port {launch.port} belongs to LM Studio")
    if replace_current:
        ok, message = stop(launch.port, require_omlx=launch.backend == "omlx", expected=expected)
        if not ok:
            raise SystemExit(message)
        print(f"  {message}", flush=True)
    if port_pids(launch.port):
        raise SystemExit(f"port {launch.port} already has a listener")
    env = {**os.environ, **launch.env}
    env[LAUNCH_MARKER] = json.dumps(
        [str(ROOT), os.getpid(), launch.backend, launch.port, launch.argv, launch.env],
        separators=(",", ":"),
    )
    if launch.backend == "omlx":
        identity = _omlx_identity(launch.port)
        identity.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        process = psutil.Process()
        temp = identity.with_suffix(f".{process.pid}.tmp")
        with temp.open("x") as stream:
            json.dump([str(ROOT), launch.port, process.pid, process.create_time()], stream)
        temp.replace(identity)
    os.chdir(ROOT)
    os.execvpe(launch.argv[0], launch.argv, env)


def restart_launch(launch: Launch, *, host: str | None, context: int | None) -> Launch:
    argv = list(launch.argv)
    if host is not None:
        if launch.backend == "omlx":
            if host != "127.0.0.1":
                raise SystemExit("oMLX requires 127.0.0.1")
        else:
            argv[argv.index("--host") + 1] = host
    if context is not None:
        if launch.backend == "omlx":
            raise SystemExit("oMLX uses the context in its model settings")
        if launch.backend == "llamacpp":
            argv[argv.index("-c") + 1] = str(context)
    if launch.model and not Path(launch.model).exists():
        raise SystemExit(f"Model no longer exists: {launch.model}")
    if not os.access(ROOT / argv[0], os.X_OK):
        raise SystemExit(f"Server executable is missing: {argv[0]}")
    if (launch.backend.startswith("mlx") and len(argv) > 1 and argv[1].endswith(".py")
            and not (ROOT / argv[1]).is_file()):
        raise SystemExit(f"Server entry point is missing: {argv[1]}")
    for flag in ("--mmproj", "--spec-draft-model", "--draft-model"):
        value = flag_value(launch.argv, flag)
        if value and not (ROOT / value).exists():
            raise SystemExit(f"Required file or directory no longer exists: {value}")
    if launch.backend == "omlx":
        base = flag_value(launch.argv, "--base-path")
        if not base or not (Path(base) / "settings.json").is_file():
            raise SystemExit("oMLX settings.json is missing")
    return replace(launch, argv=tuple(argv))


def _launcher_main(args: list[str]) -> None:
    backend, port, lmstudio_port, replace_current, *argv = args
    server_env = {}
    if argv[0] == "env":
        argv.pop(0)
        while "=" in argv[0] and (key := argv[0].partition("=")[0]) in SERVER_ENV:
            server_env[key] = argv.pop(0).partition("=")[2]
    launch_on_port(Launch(backend, int(port), tuple(argv), server_env),
                   lmstudio_port=int(lmstudio_port), replace_current=replace_current == "1")


def stop_child(child: subprocess.Popen, timeout: float = 12.0) -> None:
    """Stop and reap a server launched by this process, even before it binds."""
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=timeout)


def stop_child(child: subprocess.Popen, timeout: float = 12.0) -> None:
    """Stop and reap a server launched by this process, even before it binds."""
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=timeout)


def model_label(model: str | None) -> str:
    """Shorten an MLX model path to something readable in a status table."""
    if not model:
        return "—"
    if "/" in model:
        parts = Path(model).parts
        return "/".join(parts[-2:]) if len(parts) >= 2 else model
    return model


if __name__ == "__main__":
    _launcher_main(sys.argv[1:])
