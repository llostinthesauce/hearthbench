"""Evaluate actual local serving recipes on paired work, tool and Pi tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler
import uuid

import bench_profile_api as service
import daily_model
import local_config
import model_registry
import pi_config
import serving_lifecycle
import work_pi
from requests import RequestException
from evals.core import Case, EvalClient
from evals.datasets import challenge, fetch
from evals.offline import challenge_tools, tool_workflows, work_samples
from evals.offline.tool_diagnostics import json_key, json_object


@dataclass(frozen=True)
class Route:
    backend: str
    artifact: str
    model: str
    context: int
    output: int
    port: int

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def name(self):
        return self.backend + "/" + Path(self.artifact).name

    def command(self, config_path):
        command = ["bash", str(service.ROOT / "scripts/serve_local.sh")]
        if self.backend != "omlx":
            command.append(self.artifact)
        return [
            "env",
            "LOCAL_AI_CONFIG=" + str(config_path.resolve()),
            *command,
            "--backend",
            self.backend,
            str(self.port),
            "--host",
            "127.0.0.1",
        ]


def route(config, selector):
    if key := daily_model.catalog_alias(selector):
        entry = daily_model.catalog_entry(config, key)
        if not entry:
            raise ValueError(f"Missing oMLX profile for {key}")
        return Route("omlx", entry["artifact"], entry["model"],
                     entry["context_tokens"], entry["max_tokens"], 18334)
    if selector in ("omlx", daily_model.alias(config)) or not selector:
        daily = daily_model.selected(config)
        if not daily:
            raise ValueError("Select an installed model with --model or configure the daily oMLX alias.")
        return Route("omlx", daily.artifact, daily.alias, daily.context, daily.output, 18334)
    for backend in ("llamacpp", "mlx"):
        try:
            row = model_registry.resolve(selector, backend, Path(config["models"]["registry"]))
        except SystemExit:
            continue
        path = Path(row["path"])
        if not row["exists"] or not local_config.is_within(path, config["models"]["root"]):
            continue
        provider = pi_config.desired_providers(config)[backend]["models"][0]
        model = path.name if backend == "llamacpp" else str(path)
        return Route(backend, str(path), model, provider["contextWindow"], provider["maxTokens"], 18088)
    raise ValueError(f"No local registry match for {selector!r}")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class VerifiedClient(EvalClient):
    """Refuse a changed process, unloaded artifact or changed catalog mapping."""

    def __init__(self, route, pid, key, timeout, budget=None):
        super().__init__(
            api_base=route.url,
            model=route.model,
            api_key=key,
            timeout=timeout,
            enable_thinking=None,
            reasoning_effort=work_pi.effort(route.model),
            server_sampling=True,
            opener=build_opener(ProxyHandler({}), NoRedirect()).open,
        )
        self.route, self.pid = route, pid
        self.budget = budget or route.output  # tokens per reply, thinking included
        self.pi_thinking = None  # leave the level to work_pi
        self.calls = []

    def verify(self):
        r = self.route
        if serving_lifecycle.port_pids(r.port) != (self.pid,):
            raise RuntimeError("Benchmark listener changed")
        if r.backend == "mlx":
            actual = serving_lifecycle.loaded_model(r.port)
            if not actual or Path(actual).resolve() != Path(r.artifact).resolve():
                raise RuntimeError("Direct MLX model changed")
            return
        path = "/models/status" if r.backend == "omlx" else "/models"
        with service.local_request(
            "GET", r.url + path, headers=self._headers(), timeout=10, allow_redirects=False
        ) as response:
            response.raise_for_status()
            data = response.json()
        if r.backend == "omlx":
            matches = [m for m in data["models"] if m.get("model_alias") == r.model]
            if (
                len(matches) != 1
                or not matches[0]["loaded"]
                or matches[0]["id"] != r.artifact
                or matches[0]["max_context_window"] != r.context
                or matches[0]["max_tokens"] != r.output
            ):
                raise RuntimeError("oMLX artifact or limits changed")
        elif [m["id"] for m in data["data"]] != [r.model]:
            raise RuntimeError("GGUF alias changed")

    def complete(self, case):
        self.verify()
        result = super().complete(replace(case, max_tokens=self.budget))
        self.verify()
        self.calls.append(
            {
                "requested": self.budget,
                "prompt_tokens": result.prompt_tokens,
                "generated": result.completion_tokens,
                "reasoning_chars": result.reasoning_chars,
                "finish": result.finish_reason,
                "seconds": round(result.latency_s, 3),
                "tools": [{"name": c["name"], "arguments": c["arguments"]} for c in result.tool_calls],
            }
        )
        return result


def workflow_grade(case, score, response):
    """Score execution and reported values independently of the final wrapper."""
    expected = case.meta["scenario"].final
    stage = score.detail.partition(":")[0]
    reached = score.passed or stage in {"final_format", "format_only", "final_schema", "wrong_final_values"}
    fields = {}
    if reached:
        # Accept one unambiguous flat report for content credit, never multiple
        # reports, duplicate keys or a guessed report after an invalid action.
        text = response.text
        if text.count("{") == text.count("}") == 1:
            try:
                fields = json_object(text[text.index("{") : text.index("}") + 1])
            except ValueError:
                pass
    checks = {"authorized_steps": reached}
    checks.update({k: k in fields and json_key(fields[k]) == json_key(v) for k, v in expected.items()})
    try:
        bare = json_object(response.text)
    except ValueError:
        bare = None
    return checks, (bare is not None and bare.keys() == expected.keys()) if reached else None


def tasks(seed):
    for sample in work_samples.build_cases(seed):
        yield sample.case_id, sample.category, sample.prompt, sample
    for scenario in tool_workflows.build_cases(seed=seed, repeats=1):
        yield scenario.case_id, "tool_workflows", scenario.prompt, scenario
    for project in work_pi.projects(seed):
        yield project["case_id"], "pi_workspace", project["prompt"], project


def challenge_tasks(seed, allow_fetch=False):
    try:
        for sample in challenge.questions(seed, allow_fetch):
            yield sample.case_id, sample.category, sample.prompt, sample
    except fetch.FetchDisabled as exc:
        raise SystemExit("Missing challenge data. Use llm bench challenge --fetch --dry-run.") from exc
    for sample in challenge_tools.build_cases(seed):
        yield sample.case_id, sample.case_id, sample.prompt, sample


def evaluate(client, task, config, pi_key):
    case_id, category, prompt, sample = task
    client.calls.clear()
    detail, observed = "", []
    format_ok = None
    if category == "pi_workspace":
        r = client.route
        if r.backend == "omlx":
            entry = json.loads((pi_config.AGENT_DIR / "models.json").read_text())["providers"]["omlx"]
            (model,) = [m for m in entry["models"] if m["id"] == r.model]
            model = {
                k: model[k]
                for k in (
                    "id",
                    "contextWindow",
                    "maxTokens",
                    "reasoning",
                    "input",
                    "thinkingLevelMap",
                    "compat",
                )
                if k in model
            }
            if (model["contextWindow"], model["maxTokens"]) != (r.context, r.output):
                raise ValueError("Pi limits differ from oMLX. Check llm pi sync.")
        else:
            provider = pi_config.desired_providers(config)[r.backend]
            model = {**provider["models"][0], "compat": provider.get("compat", {})}
        model["maxTokens"] = client.budget
        client.verify()
        result, checks, observed = work_pi.run(
            sample, url=r.url, provider=r.backend, model=model, key=pi_key, timeout=client.timeout,
            thinking=client.pi_thinking,
        )
        client.verify()
        rubric = sample["rubric"]
    elif isinstance(sample, Case) and "scenario" in sample.meta:
        ((score, result),) = tool_workflows.run_cases([sample], client)
        checks, format_ok = workflow_grade(sample, score, result)
        detail = score.detail
        rubric = sample.meta["scenario"].final
    else:
        result = client.complete(Case(case_id=case_id, prompt=prompt))
        checks = sample.grade(result.text)
        format_ok = sample.format_ok(result.text)
        rubric = sample.rubric
    status = "ok"
    if result.error:
        status, detail = "request_failed", result.error.split(":")[0]
    elif result.finish_reason in {"length", "max_tokens"}:
        status = "truncated"
    elif not result.finish_reason:
        status = "incomplete"
    score = sum(checks.values()) / len(checks) if checks and status == "ok" else None
    return dict(
        id=case_id,
        category=category,
        prompt=prompt,
        answer=result.text,
        fixture_sha256=sha256(
            json.dumps(
                sample["files"]
                if category == "pi_workspace"
                else asdict(sample.meta["scenario"])
                if isinstance(sample, Case) and "scenario" in sample.meta
                else prompt,
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        checks=checks,
        rubric=rubric,
        status=status,
        score=score,
        format_ok=format_ok,
        strict=(score == 1 and format_ok is not False) if score is not None else None,
        finish=result.finish_reason,
        detail=detail,
        seconds=round(result.latency_s, 3),
        generated=result.completion_tokens,
        prompt_tokens=result.prompt_tokens,
        turns=list(client.calls),
        files_read=observed,
    )


def credentials(config, target):
    """Local keys for the server and for Pi. Only oMLX needs any."""
    if target.backend != "omlx":
        return "", ""
    base = config["serving"]["omlx"]["base_path"]
    key = json.loads((base / "settings.json").read_text())["auth"]["api_key"]
    provider = json.loads((pi_config.AGENT_DIR / "models.json").read_text())["providers"]["omlx"]
    if provider["baseUrl"].rstrip("/") != local_config.endpoint(config, "omlx"):
        raise ValueError("Pi and oMLX endpoints differ")
    pi_key = provider["apiKey"]
    if not key or not pi_key:
        raise ValueError("Missing local oMLX credentials")
    return key, pi_key


def run(args, config):
    if args.repeats <= 0 or (args.timeout is not None and args.timeout <= 0):
        raise ValueError("Repeats and timeout must be positive.")
    targets = [route(config, args.model)]
    if args.compare:
        targets.append(route(config, args.compare))
    if len({t.name for t in targets}) != len(targets):
        raise ValueError("Select two distinct model artifacts.")
    is_challenge = getattr(args, "suite", None) == "challenge"
    seed = args.seed if args.seed is not None else (0 if is_challenge else 20261212)
    label = "Challenge v1" if is_challenge else "Work v1"
    plan = []
    for trial in range(args.repeats):
        cases = challenge_tasks(seed + trial, args.fetch) if is_challenge else tasks(seed + trial)
        plan.extend((trial, task) for task in cases)
    output = args.results_dir or service.ROOT / "results" / (
        ("challenge_" if is_challenge else "work_") + time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    )
    output = Path(output).resolve()
    print(f"{label} · {len(plan)} tasks per model · seed {seed}", flush=True)
    for t in targets:
        print(
            f"  {t.name} · {work_pi.effort(t.model) or 'server default'}"
            f" · {t.context} context / {t.output} output",
            flush=True,
        )
    if args.dry_run:
        return
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    print(output, flush=True)
    files = [
        Path(__file__),
        Path(work_samples.__file__),
        Path(tool_workflows.__file__),
        Path(work_pi.__file__),
        service.ROOT / "evals/core.py",
        service.ROOT / "scripts/serve_local.sh",
        service.ROOT / "evals/offline/tool_diagnostics.py",
        Path(pi_config.__file__),
    ]
    if is_challenge:
        files.extend([Path(challenge.__file__), Path(challenge_tools.__file__)])
        files.extend(fetch.CACHE_DIR / f"challenge-v1-{k}.json" for k in challenge.SOURCES)
    manifest = dict(
        suite="challenge-v1" if is_challenge else "work-v1",
        seed=seed,
        repeats=args.repeats,
        tasks=len(plan),
        case_ids=[task[0] for _, task in plan],
        timeout=args.timeout or 1800,
        software=service.runtime_provenance(),
        hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        runs=[],
    )

    def save():
        temp = output / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(output / "manifest.json")

    save()
    for i, target in enumerate(targets):
        info = dict(
            model=target.name,
            context=target.context,
            output=target.output,
            effort=work_pi.effort(target.model) or "server_default",
            status="starting",
            path=f"run-{i + 1}.jsonl",
        )
        manifest["runs"].append(info)
        save()
        try:
            key, pi_key = credentials(config, target)
            log = Path(os.devnull) if key else output / f"server-{i + 1}.log"
            with service.owned_server(
                target.command(args.config),
                target.url,
                {"Authorization": f"Bearer {key}"} if key else {},
                log,
                model=target.model,
                startup_timeout=240,
            ) as pid:
                client = VerifiedClient(target, pid, key, manifest["timeout"])
                client.verify()
                info.update(status="running", pid=pid)
                save()
                with (output / info["path"]).open("x") as handle:
                    for trial, task in plan:
                        row = evaluate(client, task, config, pi_key)
                        row.update(trial=trial, seed=seed + trial, model=target.name)
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        print(
                            f"  {target.backend} {trial + 1}/{args.repeats} {task[0]} · "
                            f"{row['status']} · {row['score']} · {row['seconds']}s",
                            flush=True,
                        )
                        if row["status"] != "ok":
                            info["incomplete"] = True
                info["status"] = "complete"
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            subprocess.SubprocessError,
            RequestException,
        ) as exc:
            info["status"] = "startup_failed" if info["status"] == "starting" else "aborted"
            info["failure"] = type(exc).__name__
            # Only retain local validation messages. HTTP exceptions can contain
            # service responses or credentials.
            if type(exc) in (ValueError, RuntimeError, TimeoutError):
                info["failure"] += ": " + str(exc)[:240]
            print(f"  {target.backend} · {info['status']} · {info['failure']}", flush=True)
        finally:
            if info["status"] in ("starting", "running"):
                info["status"] = "interrupted"
            save()
    from work_report import report

    report(output)
    if any(r["status"] != "complete" or r.get("incomplete") for r in manifest["runs"]):
        raise SystemExit("Incomplete benchmark. See the manifest and per-task results.")
