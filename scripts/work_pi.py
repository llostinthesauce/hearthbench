"""Offline Pi work on isolated project files, with only read and ls tools."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from evals.core import Response
from scripts import daily_model, model_policy


def effort(model: str) -> str | None:
    spec = daily_model.CATALOG.get(model)
    return spec.default if spec else model_policy.required_reasoning_effort(model)



def projects(seed: int) -> list[dict]:
    rng = random.Random(seed)
    price = rng.randrange(23, 62)
    units = rng.randrange(11, 30)
    reference = f"ORD-{rng.randrange(1200, 9700)}"
    source = Path(__file__).with_name("benchmark_profiles.py").read_text()
    producer = Path(__file__).with_name("bench_profile_api.py").read_text()
    return [
        dict(
            case_id="pi_repository",
            prompt=(
                "Audit benchmark_profiles.py and bench_profile_api.py against the workload in profiles.json. "
                "Which function chooses the generation ceiling? Give both numeric limits for xhigh and "
                "disabled thinking and trace how the measured output_tokens field is populated. "
                "Does the minimum visible output include reasoning? "
                "Read all three files. Answer in at most four sentences."
            ),
            files={
                "benchmark_profiles.py": source,
                "bench_profile_api.py": producer,
                "profiles.json": json.dumps(
                    {
                        "id": "short",
                        "input_tokens": 1000,
                        "min_output_tokens": 512,
                        "max_output_tokens": 4096,
                        "xhigh_max_output_tokens": 65536,
                    },
                    indent=2,
                ),
            },
            rubric={
                "function": "Names output_token_cap",
                "xhigh": "65536 for xhigh",
                "ordinary": "4096 with thinking off",
                "minimum": "Only visible output counts",
            },
        ),
        dict(
            case_id="pi_reconciliation",
            prompt=(
                f"Reconcile {reference} in this folder. Read the policy, orders and event log. "
                "Report the billable units, net charge in whole dollars, and the event to ignore with the reason. "
                "Give the arithmetic in two or three sentences."
            ),
            files={
                "policy.md": "Charge shipped units minus returns. A repeated event ID counts once. "
                "Use the order's unit price. Never combine different orders.",
                "orders.csv": f"order,usd_per_unit\n{reference},{price}\nOTHER,91\n",
                "events.csv": f"id,order,action,units\nA1,{reference},shipped,{units}\n"
                f"A2,{reference},returned,3\nA2,{reference},returned,3\nA3,OTHER,shipped,30\n",
            },
            rubric={
                "units": str(units - 3),
                "amount": str((units - 3) * price),
                "duplicate": "A2 counted once",
            },
        ),
    ]


def grade(task: dict, answer: str, read: set[str]) -> dict[str, bool]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer.lower()).replace("*", "").replace(chr(96), "")

    def has(pattern):
        return bool(re.search(pattern, text))

    checks = {"inspected_files": set(task["files"]) <= read}
    if task["case_id"] == "pi_repository":
        checks.update(
            function=has(r"\boutput_token_cap\b"),
            xhigh=has(r"\bxhigh\b.{0,55}\b65536\b|\b65536\b.{0,38}\b(?:for |with )?xhigh\b"),
            ordinary=has(
                r"(?:off|disabled|non.thinking|ordinary|otherwise|without thinking).{0,55}\b4096\b"
                r"|\b4096\b.{0,48}(?:off|disabled|non.thinking|without thinking)"
            ),
            minimum=has(
                r"(?:exclud|does(?:n't| not) (?:include|count)|ignores?|without|omits?).{0,36}reasoning"
                r"|reasoning.{0,44}(?:excluded|does(?:n't| not) count|not (?:counted|included))"
                r"|only (?:the )?(?:visible|answer|final)|visible (?:answer|output) tokens only"
            ),
        )
    else:
        units, amount = (task["rubric"][key] for key in ("units", "amount"))
        checks.update(
            units=has(
                rf"\b{units}\b.{{0,16}}(?:units|billable|[x×*])|(?:units|billable).{{0,18}}\b{units}\b"
            ),
            amount=has(rf"\b{amount}\b"),
            duplicate=has(r"\ba2\b") and has(r"once|duplicat|repeat|second occurrence"),
        )
    return checks


def run(task: dict, *, url: str, provider: str, model: dict, key: str, timeout: int, thinking: str | None = None):
    """Only the chosen loopback provider is installed for this invocation."""
    endpoint = urlsplit(url)
    if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or endpoint.username:
        raise ValueError("Pi work requires a local endpoint")
    with tempfile.TemporaryDirectory(prefix="llm-work-") as folder:
        agent = Path(folder) / "agent"
        project = Path(folder) / "project"
        agent.mkdir()
        project.mkdir()
        for name, text in task["files"].items():
            (project / name).write_text(text)
        profile = {
            "baseUrl": url,
            "api": "openai-completions",
            "apiKey": "$PI_WORK_KEY",
            "models": [model],
            "authHeader": True,
        }
        (agent / "models.json").write_text(json.dumps({"providers": {provider: profile}}))
        command = [
            "pi",
            "--agent-dir",
            str(agent),
            "--offline",
            "--no-session",
            "--no-context-files",
            "--no-skills",
            "--no-extensions",
            "--no-mcp",
            "--no-themes",
            "--no-prompt-templates",
            "--no-approve",
            "--tools",
            "read,ls",
            "--mode",
            "json",
            "--model",
            f"{provider}/{model['id']}",
            "--system-prompt",
            "Use only read and ls in the current project. Inspect the files before answering.",
            "--print",
            task["prompt"],
        ]
        expected = thinking or effort(model["id"])
        if expected:
            command[1:1] = ["--thinking", expected]
        env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR") if k in os.environ}
        env.update(HOME=folder, PI_OFFLINE="1", PI_WORK_KEY=key or "dummy", NO_PROXY="127.0.0.1")
        start = time.monotonic()
        try:
            # Pi waits for piped input to end, so an inherited pipe would hang it forever.
            result = subprocess.run(
                command, env=env, cwd=project, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return Response("", error="Pi timeout", latency_s=time.monotonic() - start), {}, []
        elapsed = time.monotonic() - start
        if result.returncode:
            return Response("", error=f"Pi exit {result.returncode}", latency_s=elapsed), {}, []
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        messages = [event["message"] for event in events if event.get("type") == "message_end"]
        turns = [m for m in messages if m["role"] == "assistant"]
        if not turns or any(m.get("model") != model["id"] or m.get("provider") != provider for m in turns):
            return Response("", error="Pi model identity mismatch", latency_s=elapsed), {}, []
        if expected and any(m.get("thinkingLevel") != expected for m in turns):
            return Response("", error="Pi reasoning level mismatch", latency_s=elapsed), {}, []
        ok = {m["toolCallId"] for m in messages if m["role"] == "toolResult" and not m.get("isError")}
        reads = set()
        for turn in turns:
            for block in turn["content"]:
                if block.get("type") == "toolCall" and block.get("name") == "read" and block.get("id") in ok:
                    path = (project / block["arguments"]["path"]).resolve()
                    if path.parent == project.resolve():
                        reads.add(path.name)
        answer = "".join(block["text"] for block in turns[-1]["content"] if block["type"] == "text")
        response = Response(
            answer,
            prompt_tokens=sum(m["usage"]["input"] for m in turns),
            completion_tokens=sum(m["usage"]["output"] for m in turns),
            finish_reason=turns[-1]["stopReason"],
            latency_s=elapsed,
            error="Pi request failed" if any(m["stopReason"] in ("error", "aborted") for m in turns) else "",
        )
        return response, grade(task, answer, reads), sorted(reads)
