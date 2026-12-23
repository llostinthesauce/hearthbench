#!/usr/bin/env python3
"""Unit tests for the pure logic in webgui/serve.py.

These cover the data-shaping the GUI depends on — the parts where a wrong
answer silently corrupts what the user can launch — not the HTTP plumbing.
Run: python3 -m pytest webgui/test_serve.py   (or: python3 webgui/test_serve.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from subprocess import TimeoutExpired

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_gui_state(monkeypatch):
    monkeypatch.setattr(serve, "_CHILDREN", {})
    monkeypatch.setattr(serve, "_PORT_MODEL", {})
    monkeypatch.setattr(serve, "_last_activity", serve.time.time())
    monkeypatch.setattr(serve, "_shutting_down", False)


# --- port routing -----------------------------------------------------------

def test_port_for_routes_llamacpp_to_8080():
    assert serve.port_for("llamacpp") == 8080


def test_port_for_routes_all_mlx_variants_to_8085():
    # mlx, mlx-kv and mlx-vlm are three flavors of the same server/port; a
    # regression that split them would proxy chat to a dead port.
    assert serve.port_for("mlx") == 8085
    assert serve.port_for("mlx-kv") == 8085
    assert serve.port_for("mlx-vlm") == 8085


def test_port_for_unknown_backend_falls_back_to_llamacpp():
    assert serve.port_for("nonsense") == 8080


# --- instruct family shaping ------------------------------------------------

def _fake_rows(monkeypatch, rows):
    monkeypatch.setattr(serve.model_registry, "iter_models", lambda _cfg: rows)


def test_instruct_family_offers_only_plain_backends(monkeypatch):
    # mlx-kv (mlx_vlm + KV q8) is intentionally NOT offered in the GUI picker —
    # it's a niche CLI-only variant. A plain on-disk MLX family shows just "mlx".
    _fake_rows(monkeypatch, [
        {"family_id": "fam", "aliases": ["fam"], "backend": "mlx",
         "exists": True, "use_case": "x", "quant": "4bit", "mtp_supported": False},
    ])
    fams = serve.instruct_families()
    assert len(fams) == 1
    assert fams[0]["backends"] == ["mlx"]
    assert fams[0]["type"] == "instruct"


def test_instruct_family_surfaces_mlx_vlm_pin(monkeypatch):
    # The resolved MLX server is surfaced so the UI can name the exact backend.
    _fake_rows(monkeypatch, [
        {"family_id": "fam", "aliases": ["fam"], "backend": "mlx", "exists": True,
         "use_case": "", "quant": "4bit", "mtp_supported": False, "mlx_server": "mlx_vlm"},
    ])
    assert serve.instruct_families()[0]["mlx_server"] == "mlx_vlm"


def test_instruct_family_hides_backends_not_on_disk(monkeypatch):
    # A registry row whose weights are missing must not be offered — launching
    # it would error or (for MLX repo-ids) trigger a download.
    _fake_rows(monkeypatch, [
        {"family_id": "fam", "aliases": ["fam"], "backend": "llamacpp",
         "exists": False, "use_case": "", "quant": "?", "mtp_supported": True},
    ])
    assert serve.instruct_families() == []


def test_instruct_family_flags_mtp_only_from_ondisk_llamacpp(monkeypatch):
    _fake_rows(monkeypatch, [
        {"family_id": "fam", "aliases": ["fam"], "backend": "llamacpp",
         "exists": True, "use_case": "", "quant": "Q4", "mtp_supported": True},
    ])
    assert serve.instruct_families()[0]["mtp_supported"] is True


def test_model_catalog_has_no_outside_registry_base_models(monkeypatch):
    _fake_rows(monkeypatch, [])

    assert serve.model_catalog() == {"instruct": [], "base": []}


# --- serve_model command construction ---------------------------------------

class _FakeChild:
    pid = 4242

    def __init__(self, returncode=None, *, needs_kill=False):
        self.returncode = returncode
        self.needs_kill = needs_kill
        self.signals = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.signals.append("term")

    def kill(self):
        self.signals.append("kill")

    def wait(self, timeout):
        if self.needs_kill and self.signals == ["term"]:
            raise TimeoutExpired("fixture", timeout)
        self.returncode = 0
        return self.returncode


def _capture_launch(monkeypatch):
    """Stub out resolve / kill / Popen; return a list that records the launch cmd."""
    captured = []
    monkeypatch.setattr(serve.model_registry, "resolve", lambda *a, **k: {"exists": True})
    monkeypatch.setattr(serve, "_validate_launch", lambda cmd, env: None)
    monkeypatch.setattr(serve, "_kill_port", lambda port: None)
    monkeypatch.setattr(serve.subprocess, "Popen",
                        lambda cmd, **kw: captured.append(cmd) or _FakeChild())
    return captured


def test_serve_model_omits_no_mtp_by_default(monkeypatch):
    captured = _capture_launch(monkeypatch)
    result = serve.serve_model("qwen35", "llamacpp")
    assert "--no-mtp" not in captured[0]
    assert result["port"] == 8080 and result["no_mtp"] is False


def test_serve_model_passes_no_mtp_when_requested(monkeypatch):
    # The UI's MTP-off path must actually reach serve_local.sh, or toggling it
    # would silently do nothing.
    captured = _capture_launch(monkeypatch)
    serve.serve_model("qwen35", "llamacpp", no_mtp=True)
    assert "--no-mtp" in captured[0]


def test_serve_model_rejects_unknown_backend(monkeypatch):
    _capture_launch(monkeypatch)
    try:
        serve.serve_model("qwen35", "bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_serve_model_resolves_through_configured_registry(monkeypatch):
    seen = []
    monkeypatch.setattr(
        serve.model_registry,
        "resolve",
        lambda selector, backend, registry: seen.append((selector, backend, registry))
        or {"exists": True, "path": "/models/fixture"},
    )
    monkeypatch.setattr(serve, "_validate_launch", lambda cmd, env: None)
    monkeypatch.setattr(serve, "_kill_port", lambda _port: None)
    monkeypatch.setattr(serve.subprocess, "Popen", lambda _cmd, **_kw: _FakeChild())

    serve.serve_model("fixture", "mlx")

    assert seen == [("fixture", "mlx", serve.MODEL_REGISTRY)]


# --- proxy model-field injection --------------------------------------------
# The MLX servers disagree on the "model" field: mlx_vlm NEEDS the launched path
# (else it loads a default model and 500s offline); mlx_lm 404s on a wrong cached
# id but accepts its own path. The proxy must echo back exactly what was launched.

import json as _json


def _inject(body, port):
    # _inject_model doesn't touch self; call it unbound for a focused test.
    return serve.Handler._inject_model(None, body, port)


def test_inject_pins_launched_path_when_model_absent(monkeypatch):
    monkeypatch.setattr(serve, "_PORT_MODEL", {8085: "/models/gemma-e4b"})
    child = _FakeChild()
    serve._CHILDREN[8085] = child
    monkeypatch.setattr(serve.serving_lifecycle, "port_pids", lambda _p: (child.pid,))
    out = _inject(b'{"messages": [], "stream": true}', 8085)
    assert _json.loads(out)["model"] == "/models/gemma-e4b"


@pytest.mark.parametrize("returncode,pids", [(None, (9,)), (0, (_FakeChild.pid,))])
def test_inject_uses_replacement_listener_model(monkeypatch, returncode, pids):
    serve._CHILDREN[8085] = _FakeChild(returncode)
    serve._PORT_MODEL[8085] = "/models/old"
    monkeypatch.setattr(serve.serving_lifecycle, "port_pids", lambda _p: pids)
    monkeypatch.setattr(serve.serving_lifecycle, "loaded_model", lambda _p: "/models/replacement")

    assert _json.loads(_inject(b'{"messages": []}', 8085))["model"] == "/models/replacement"


def test_inject_does_not_override_explicit_client_model(monkeypatch):
    monkeypatch.setattr(serve, "_PORT_MODEL", {8085: "/models/gemma-e4b"})
    out = _inject(b'{"model": "chosen", "messages": []}', 8085)
    assert _json.loads(out)["model"] == "chosen"


def test_inject_locks_qwen4_and_preserves_other_template_fields(monkeypatch):
    monkeypatch.setattr(serve, "_current_model", lambda _: "/models/Qwen4-35B-A3B-Q4_K_M.gguf")
    payload = {"messages": [], "reasoning_effort": "low",
               "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}}
    sent = _json.loads(_inject(_json.dumps(payload).encode(), 8080))
    assert sent["reasoning_effort"] == "xhigh" and sent["enable_thinking"]
    assert sent["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": True,
    }


def test_inject_uses_the_running_servers_own_path_when_this_gui_did_not_launch_it(monkeypatch):
    # A server started in a prior process (or from the CLI) has no _PORT_MODEL
    # record, but its `--model` argument is exactly what it serves under — so
    # this is the running server's own answer, not a guessed id.
    monkeypatch.setattr(serve, "_PORT_MODEL", {})
    monkeypatch.setattr(
        serve.serving_lifecycle, "loaded_model", lambda port: "/models/from-argv"
    )
    out = _inject(b'{"messages": []}', 8085)
    assert _json.loads(out)["model"] == "/models/from-argv"


def test_inject_noop_when_nothing_is_running(monkeypatch):
    # Nothing to read a path from → unchanged, rather than injecting an id that
    # would 404 on mlx_lm.
    monkeypatch.setattr(serve, "_PORT_MODEL", {})
    monkeypatch.setattr(serve.serving_lifecycle, "loaded_model", lambda port: None)
    body = b'{"messages": []}'
    assert _inject(body, 8085) == body


def test_inject_passes_through_non_json(monkeypatch):
    monkeypatch.setattr(serve, "_PORT_MODEL", {8085: "/m"})
    assert _inject(b"not json", 8085) == b"not json"


def test_serve_model_records_launched_path(monkeypatch):
    monkeypatch.setattr(serve.model_registry, "resolve",
                        lambda *a, **k: {"exists": True, "path": "/models/qwen27"})
    monkeypatch.setattr(serve, "_validate_launch", lambda cmd, env: None)
    monkeypatch.setattr(serve, "_kill_port", lambda port: None)
    monkeypatch.setattr(serve.subprocess, "Popen", lambda cmd, **kw: _FakeChild())
    monkeypatch.setattr(serve, "_PORT_MODEL", {})
    result = serve.serve_model("qwen27", "mlx")
    assert result["model_path"] == "/models/qwen27"
    assert serve._PORT_MODEL[8085] == "/models/qwen27"


# --- chat template must not be force-overridden -----------------------------

def test_gemma4_chat_template_not_forced():
    # Forcing --chat-template gemma2 on the gemma-4-26B QAT GGUF (which carries
    # its own <|turn>/<|channel> thinking template) mangles the prompt and the
    # model collapses into garbage ("9b 9b 9b…"). Empty = use the embedded one.
    assert serve.model_registry._chat_template("gemma4") == ""


# --- idle watchdog ----------------------------------------------------------

def test_should_shutdown_true_when_idle_past_timeout(monkeypatch):
    monkeypatch.setattr(serve, "_active_requests", 0)
    monkeypatch.setattr(serve, "_last_activity", serve.time.time() - 600)
    assert serve._should_shutdown(300) is True


def test_should_shutdown_false_when_recently_active(monkeypatch):
    monkeypatch.setattr(serve, "_active_requests", 0)
    monkeypatch.setattr(serve, "_last_activity", serve.time.time())
    assert serve._should_shutdown(300) is False


def test_should_shutdown_false_while_generation_in_flight(monkeypatch):
    # A long generation must NOT be killed mid-stream: in-flight requests block
    # the idle shutdown even if the last-activity stamp looks old.
    monkeypatch.setattr(serve, "_active_requests", 1)
    monkeypatch.setattr(serve, "_last_activity", serve.time.time() - 600)
    assert serve._should_shutdown(300) is False


def test_enter_leave_request_balances_active_count(monkeypatch):
    monkeypatch.setattr(serve, "_active_requests", 0)
    serve._enter_request()
    assert serve._active_requests == 1
    serve._leave_request()
    assert serve._active_requests == 0


def test_unload_without_children_never_stops_external_listener(monkeypatch):
    monkeypatch.setattr(serve.serving_lifecycle, "stop", lambda _p: pytest.fail("must not stop a port"))
    serve._PORT_MODEL[8085] = "/models/stale"

    serve._unload_all_models()


def test_unload_stops_only_live_gui_children_including_before_port_bind(monkeypatch):
    monkeypatch.setattr(serve.serving_lifecycle, "stop", lambda _p: pytest.fail("must not stop a port"))
    monkeypatch.setattr(serve.serving_lifecycle, "port_pids", lambda _p: pytest.fail("must not use listener PIDs"))
    exited = _FakeChild(returncode=0)
    starting = _FakeChild(needs_kill=True)
    serve._CHILDREN.update({8080: exited, 8085: starting})

    serve._unload_all_models()

    assert exited.signals == []  # a reused PID or port cannot change this child's identity
    assert starting.signals == ["term", "kill"]
    assert starting.returncode == 0
    assert not serve._CHILDREN
    assert not serve._enter_request()


def test_idle_watchdog_commits_shutdown_before_releasing_the_server_loop(monkeypatch):
    monkeypatch.setattr(serve, "_last_activity", serve.time.time() - 600)
    monkeypatch.setattr(serve.time, "sleep", lambda _seconds: None)
    callbacks = []

    class Server:
        def shutdown(self):
            callbacks.append(serve._enter_request())

    serve._idle_watchdog(Server(), 300)

    assert callbacks == [False]


def test_ctrl_c_reaps_child_and_closes_server_without_shutting_down_same_thread(monkeypatch):
    child = _FakeChild()
    serve._CHILDREN[8085] = child
    monkeypatch.setattr(sys, "argv", ["serve.py", "--idle-timeout", "0", "--no-open"])
    closed = []

    class Server:
        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            closed.append(True)

    monkeypatch.setattr(serve, "GuiServer", lambda *_args: Server())

    serve.main()

    assert child.signals == ["term"]
    assert closed == [True]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_status_reports_only_the_serving_ports(monkeypatch):
    """The GUI should report only the two model-server ports it manages."""
    monkeypatch.setattr(serve, "_probe", lambda _port: (False, None))
    assert [row["port"] for row in serve.status()] == [8080, 8085]


# --- browser request guard --------------------------------------------------
# The GUI is unauthenticated and can stop model servers, so another web page
# must not drive it by DNS rebinding or by cross-site POSTs.

def test_refusal_allows_the_gui_page_and_cli_clients():
    assert serve.request_refusal({"Host": "127.0.0.1:7860"}, "127.0.0.1") is None
    assert serve.request_refusal(
        {"Host": "localhost:7860", "Origin": "http://localhost:7860", "Sec-Fetch-Site": "same-origin"},
        "127.0.0.1") is None
    assert serve.request_refusal({}, "127.0.0.1") is None


def test_refusal_blocks_a_rebound_hostname():
    assert serve.request_refusal(
        {"Host": "attacker.example:7860"}, "127.0.0.1") == "unexpected Host header"


def test_refusal_blocks_cross_site_requests_but_not_opening_the_page():
    cross = {"Host": "127.0.0.1:7860", "Sec-Fetch-Site": "cross-site"}
    assert serve.request_refusal(cross, "127.0.0.1") == "cross-site request refused"
    assert serve.request_refusal(
        {"Host": "127.0.0.1:7860", "Origin": "https://attacker.example"},
        "127.0.0.1") == "cross-site request refused"
    assert serve.request_refusal(cross, "127.0.0.1", navigation=True) is None


def test_refusal_trusts_any_host_when_deliberately_bound_to_all_interfaces():
    assert serve.request_refusal({"Host": "192.0.2.5:7860"}, "0.0.0.0") is None


class _StopRequest:
    def __init__(self, body: bytes):
        self.body, self.sent = body, []

    def _read_body(self):
        return self.body

    def _send_json(self, payload, code=200):
        self.sent.append((code, payload))


def test_stop_refuses_ports_this_gui_does_not_manage(monkeypatch):
    # /api/stop kills whatever listens on the port; it must never reach sshd,
    # another app's backend on :8000 or any other process of the owner's.
    killed = []
    monkeypatch.setattr(serve, "_kill_port", killed.append)
    monkeypatch.setattr(serve, "_touch", lambda: None)
    for port in (22, 8000):
        request = _StopRequest(_json.dumps({"port": port}).encode())
        serve.Handler._handle_stop(request)
        assert request.sent[0][0] == 400
    request = _StopRequest(b'{"port": 8085}')
    serve.Handler._handle_stop(request)
    assert request.sent == [(200, {"ok": True})]
    assert killed == [8085]
