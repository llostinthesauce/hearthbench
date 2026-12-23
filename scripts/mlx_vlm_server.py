#!/usr/bin/env python3
"""Run upstream mlx_vlm with core request defaults, without package edits."""

from __future__ import annotations
import json
import os
import secrets
import sys


class PolicyMiddleware:
    """Fill omitted sampling fields before upstream Pydantic normalization.

    Preserve explicit sampling values and enforce required reasoning for the served model.
    The default_model alias follows the startup model, matching mlx_lm clients.
    Images, tools, messages and streaming response events pass through intact.
    """

    PATHS = {
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/v1/responses",
        "/responses",
    }
    KEYS = {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "repetition_context_size",
        "presence_context_size",
        "enable_thinking",
        "reasoning_effort",
        "thinking_budget",
    }

    def __init__(self, app, policy, thinking=None, *, served_model=None):
        self.app, self.policy, self.thinking = app, policy, thinking
        self.served_model = served_model

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in self.PATHS
        ):
            return await self.app(scope, receive, send)
        events = []
        while True:
            event = await receive()
            events.append(event)
            if event["type"] != "http.request" or not event.get("more_body", False):
                break
        if events[-1]["type"] == "http.request":
            body = b"".join(event.get("body", b"") for event in events)
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeError):
                payload = None
            if isinstance(payload, dict):
                # mlx_lm resolves this stable client alias, but upstream mlx_vlm
                # treats it as a model repo ID and evicts the loaded local model.
                if self.served_model is not None and payload.get("model") == "default_model":
                    payload["model"] = self.served_model
                defaults = dict(self.policy["sampling"])
                thinking = payload.get("enable_thinking", self.thinking)
                nested = payload.get("chat_template_kwargs", {})
                if isinstance(nested, dict):
                    thinking = nested.get("enable_thinking", thinking)
                if thinking is True:
                    defaults.update(
                        self.policy.get("sampling_recipes", {})
                        .get("thinking", {})
                        .get("sampling", {})
                    )
                if self.thinking is not None:
                    defaults["enable_thinking"] = self.thinking
                if "repetition_context_size" in defaults:
                    defaults["presence_context_size"] = defaults[
                        "repetition_context_size"
                    ]
                # Model policy reasoning_budget maps to upstream VLM's field.
                if "reasoning_budget" in defaults:
                    defaults["thinking_budget"] = defaults["reasoning_budget"]
                if isinstance(nested, dict) and "enable_thinking" in nested:
                    defaults["enable_thinking"] = nested["enable_thinking"]
                for key in self.KEYS:
                    if key in defaults:
                        payload.setdefault(key, defaults[key])
                required_effort = self.policy.get("required_reasoning_effort")
                if required_effort and payload.get("model") in (None, self.served_model):
                    required = {"enable_thinking": True, "reasoning_effort": required_effort}
                    payload.update(required)
                    template = dict(nested) if isinstance(nested, dict) else {}
                    for settings in (payload, template):
                        settings.pop("thinking_budget", None)
                        settings.pop("reasoning_budget", None)
                    payload["chat_template_kwargs"] = {**template, **required}
                    # Upstream gives Responses-style reasoning precedence over
                    # reasoning_effort when both are present.
                    if "reasoning" in payload:
                        reasoning = payload["reasoning"]
                        reasoning = reasoning if isinstance(reasoning, dict) else {}
                        payload["reasoning"] = {**reasoning, "effort": required_effort}
                # Upstream falls back to a fixed seed when none is sent, so
                # every sampled reply repeated exactly and "regenerate" never
                # changed anything. A request that names a seed keeps it.
                if payload.get("seed") is None:
                    payload["seed"] = secrets.randbelow(2**31)
                body = json.dumps(payload).encode()
                events = [{"type": "http.request", "body": body, "more_body": False}]
                scope = dict(scope)
                scope["headers"] = [
                    (key, value)
                    for key, value in scope.get("headers", [])
                    if key.lower() != b"content-length"
                ] + [(b"content-length", str(len(body)).encode())]
        pending = iter(events)

        async def replay():
            try:
                return next(pending)
            except StopIteration:
                return await receive()

        await self.app(scope, replay, send)


def configure_prefix_cache():
    """Bound memory-only cross-request reuse; explicit operator overrides win."""
    for name, value in {
        "APC_ENABLED": "1",
        "APC_DISK_ENABLED": "0",
        "APC_MEMORY_MAX_GB": "7",
        "APC_MEMORY_RESERVE_GB": "1",
    }.items():
        os.environ.setdefault(name, value)


def main():
    # Ours, not upstream's: its argument parser rejects anything it does not know.
    if "--fatal-worker" in sys.argv:
        sys.argv.remove("--fatal-worker")
        from mlx_server_guard import MLX_VLM_WORKER, exit_when_worker_dies

        exit_when_worker_dies(*MLX_VLM_WORKER)
    # Configure before importing the upstream runtime, which reads its environment.
    configure_prefix_cache()
    from model_policy import resolve_policy
    from mlx_vlm.server import cli
    import mlx_vlm.server as server
    import uvicorn

    index = sys.argv.index("--model")
    served_model = sys.argv[index + 1]
    policy = resolve_policy(served_model, "mlx")
    thinking = True if "--enable-thinking" in sys.argv else None
    original = uvicorn.run

    def run(target, *args, **kwargs):
        server.app = PolicyMiddleware(server.app, policy, thinking, served_model=served_model)
        return original(target, *args, **kwargs)

    uvicorn.run = run
    cli.main()


if __name__ == "__main__":
    main()
