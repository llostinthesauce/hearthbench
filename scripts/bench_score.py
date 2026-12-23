"""Run one model through every task in the Hearthbench score and save each answer."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path

import bench_work
import hearth_score as score
import work_pi
import work_report
from requests import RequestException

service = bench_work.service

# The server answered and turned the request down. Asked again, it would do the same.
REFUSED = re.compile(r"http_(?:400|413|422)\b")
GIVE_UP_AFTER = 3  # failed requests in a row
SPEED_PROMPT, SPEED_REPLY = 1024, 8192


def state(error: str, finish: str) -> str:
    if error:
        return "refused" if REFUSED.match(error) else "failed"
    if finish in ("length", "max_tokens"):
        return "truncated"
    return "ok" if finish else "failed"


def ask(client, part: str, task: tuple, config: dict, pi_key: str) -> dict:
    """Send one task with its own suite's grader and return the row to store."""
    from evals.core import Case
    from evals.offline.hard_problems import Problem, grade
    from evals.registry import EVALS

    case_id, category, prompt, sample = task
    if part in ("work", "challenge"):
        row = bench_work.evaluate(client, task, config, pi_key)
        if part == "challenge":
            row = work_report.challenge_review(row)
        status = {"request_failed": state(row["detail"] or "failed", ""), "incomplete": "failed"}.get(
            row["status"], row["status"])
        value, passed, exact = row["score"], None, row["strict"]
        keep = {key: row[key] for key in ("answer", "checks", "rubric", "detail", "finish", "seconds", "generated",
                                          "prompt_tokens", "turns", "files_read")}
    else:
        client.calls.clear()
        # Stability means nothing unless every reply uses temperature 0.
        client.server_sampling = part != "determinism"
        started = time.monotonic()
        try:
            if isinstance(sample, Problem):
                result = client.complete(Case(case_id=case_id, prompt=prompt))
                passed, bare, detail = grade(sample, result.text)
                value, exact = None, passed and bare
            else:
                suite = EVALS["agentic" if "task_id" in sample.meta else part]
                if suite.run_cases:
                    ((verdict, result),) = suite.run_cases([sample], client)
                else:
                    result = client.complete(sample)
                    verdict = (None if part == "determinism" else suite.score_response(sample, result)
                               if suite.score_response else suite.score(sample, result.text))
                value, passed, detail = (verdict.value, verdict.passed, verdict.detail) if verdict else (None, None, "")
                exact = passed
        finally:
            client.server_sampling = True
        status = state(result.error, result.finish_reason)
        keep = dict(answer=result.text, detail=result.error[:200] or detail, finish=result.finish_reason,
                    seconds=round(time.monotonic() - started, 3), generated=result.completion_tokens,
                    prompt_tokens=result.prompt_tokens, turns=list(client.calls),
                    tool_calls=[{"name": c["name"], "arguments": c["arguments"]} for c in result.tool_calls])
    good = status == "ok"
    return dict(part=part, id=case_id, category=category, status=status,
                # Stability is graded later, against the other repeat.
                credit=score.credit_of(part, value, passed) if good and part != "determinism" else None, exact=exact if good else None, **keep)


def measure_speed(client, key: str) -> dict:
    """One streamed reply to a 1,000-token prompt. It isn't part of the score."""
    try:
        encoding = service.load_encoding()
    except ValueError:
        return dict(status="skipped", detail="Run llm bench --prepare-tokenizer once to measure speed.")
    prompt = service.build_prompt(encoding, SPEED_PROMPT, 512, seed=20261219, nonce="score-v1")
    client.verify()
    data = service.measure_request(
        client.route.url, client.route.model, prompt, SPEED_REPLY, encoding,
        headers={"Authorization": f"Bearer {key}"} if key else {}, temperature=0.0, timeout=client.timeout,
        thinking=True)
    client.verify()
    return {name: value for name, value in data.items() if isinstance(value, (int, float, str, type(None)))
            and name not in ("content", "reasoning", "answer", "text")}


def planned_tasks(quick: bool = False) -> list[tuple]:
    """Every task as (part, trial, seed, task), refusing anything that isn't this version's."""
    plan = []
    for part in score.PARTS:
        listed = score.tasks(part.name)
        if len(listed) != part.tasks or score.fingerprint(listed) != part.sha256:
            raise SystemExit(f"The {part.title.lower()} tasks in this checkout aren't the ones in score "
                             f"{score.VERSION}, so a run wouldn't be comparable. See docs/SCORE.md.")
        if quick:  # stability needs both repeats, and Pi is worth checking on its own
            listed = listed[:2] if part.name == "determinism" else [
                listed[0], *(item for item in listed if item[0] == 0 and item[2][0] == "pi_reconciliation")]
        plan += [(part.name, trial, seed, task) for trial, seed, task in listed]
    return plan


def runtime_of(target, config: dict, software: dict) -> str:
    """The program that served the model, with its version."""
    versions = software.get("runtimes", {})
    name, package = {"omlx": ("oMLX", "oMLX"), "llamacpp": ("llama.cpp", "llama.cpp (brew)")}.get(
        target.backend, ("mlx_lm", "mlx-lm"))
    if target.backend == "mlx":
        row = bench_work.model_registry.resolve(target.artifact, "mlx", Path(config["models"]["registry"]))
        if row.get("mlx_server") == "mlx_vlm":
            name, package = "mlx_vlm", "mlx-vlm"
    return f"{name} {versions[package]}" if versions.get(package) else name


def think_hard(client) -> None:
    """Use the model's highest thinking setting for every request, in Pi too.

    Models with levels already carry theirs. The rest only have thinking on or off, and a
    template that can't think ignores the switch.
    """
    if client.reasoning_effort is None:
        client.enable_thinking = True
    client.pi_thinking = client.reasoning_effort or "xhigh"


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def describe(result: dict) -> str:
    """The summary printed after a run."""
    head = (f"Hearthbench score {score.VERSION}: {result['score']:.0f} out of 100, give or take {result['margin']:.0f}"
            if result["complete"] else f"No score: {result['finished']} of {result['planned']} tasks finished")
    lines = [head, ""]
    for group, title in score.GROUPS.items():
        share = result["groups"][group]
        lines.append(f"  {title:<22}{'unfinished' if share is None else format(share, '.0%'):>11}")
        for part in (p for p in score.PARTS if p.group == group):
            item = result["parts"][part.name]
            shown = "not run" if not item["done"] else f"{item['credit']:g}/{item['graded']}" if part.name != "work" \
                else f"{item['share']:.0%}"
            if item["done"] < part.tasks:
                shown += f", {part.tasks - item['done']} to go"
            lines.append(f"    {part.title:<26}{shown:>12}   worth {part.weight:g}")
    lines += ["", f"  Cut off: {result['cut_off']}   Refused by the server: {result['refused']}   "
              f"Right but in the wrong format: {result['format_misses']}",
              f"  Time: {result['seconds'] / 60:.0f} min   Tokens written: {result['generated']:,}"]
    return "\n".join(lines)


def run(args, config) -> None:
    plan = planned_tasks(args.quick)
    if args.resume:
        output = Path(args.resume).resolve()
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("suite") != "score-" + score.VERSION:
            raise SystemExit(f"{args.resume} isn't a score {score.VERSION} run.")
        if args.quick != manifest["quick"]:
            raise SystemExit("Resume with the same --quick setting the run started with.")
        selector = args.model or manifest["selector"]
    else:
        output = Path(args.results_dir or service.ROOT / "results" / (
            time.strftime("score_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])).resolve()
        manifest, selector = None, args.model
    target = bench_work.route(config, selector)
    if target.context < score.CONTEXT_TOKENS or target.output < score.REPLY_TOKENS:
        raise SystemExit(f"{target.name} is set up for {target.context:,} tokens of context and {target.output:,} per "
                         f"reply. The score needs {score.CONTEXT_TOKENS:,} and {score.REPLY_TOKENS:,}.")
    if not shutil.which("pi"):
        raise SystemExit("Four of the everyday tasks run through the Pi coding agent. Install pi first.")
    effort = work_pi.effort(target.model) or "enabled"
    software = service.runtime_provenance()
    setup = dict(model=target.name, effort=effort, runtime=runtime_of(target, config, software),
                 tasks_sha256=score.tasks_sha(), graders_sha256=score.graders(), software=software)
    if manifest:
        same = [name for name in ("model", "effort", "runtime", "tasks_sha256", "graders_sha256") if manifest[name] != setup[name]]
        if manifest["software"].get("runtimes") != setup["software"].get("runtimes"):
            same.append("runtime versions")
        if same:
            raise SystemExit("Can't resume, because this has changed since the run started: " + ", ".join(same))
    path = output / "run-1.jsonl"
    finished = {(r["part"], r["trial"], r["id"]) for r in load_rows(path) if r["status"] in score.FINISHED}
    todo = [item for item in plan if (item[0], item[1], item[3][0]) not in finished]
    print(f"Hearthbench score {score.VERSION} · {target.name} · {effort} · {len(todo)} of {len(plan)} tasks to run"
          + (" · quick check, no score" if args.quick else ""), flush=True)
    if args.dry_run:
        for part in score.PARTS:
            print(f"  {part.title:<26}{sum(item[0] == part.name for item in plan):>4} tasks   worth {part.weight:g}")
        return
    if not manifest:
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        manifest = dict(suite="score-" + score.VERSION, quick=args.quick, selector=selector, **setup,
                        context=target.context, output=score.REPLY_TOKENS, timeout=score.TIMEOUT_S,
                        weights={part.name: part.weight for part in score.PARTS}, tasks=len(plan), path=path.name,
                        sessions=[])
    print(output, flush=True)
    session = dict(started=datetime.now().isoformat(timespec="seconds"), status="starting")
    manifest["sessions"].append(session)

    def save():
        temp = output / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(output / "manifest.json")

    save()
    try:
        key, pi_key = bench_work.credentials(config, target)
        log = Path(os.devnull) if key else output / f"server-{len(manifest['sessions'])}.log"
        with service.owned_server(target.command(args.config), target.url,
                                  {"Authorization": f"Bearer {key}"} if key else {}, log, model=target.model,
                                  startup_timeout=300) as pid:
            client = bench_work.VerifiedClient(target, pid, key, score.TIMEOUT_S, score.REPLY_TOKENS)
            think_hard(client)
            client.verify()
            session["status"] = "running"
            if manifest.get("speed", {}).get("status") not in ("ok", "truncated"):
                manifest["speed"] = measure_speed(client, key)
            save()
            failures = 0
            with path.open("a") as handle:
                for number, (part, trial, seed, task) in enumerate(todo, 1):
                    row = ask(client, part, task, config, pi_key)
                    if row["status"] == "refused":  # make sure before counting it as wrong
                        row = ask(client, part, task, config, pi_key)
                    row.update(trial=trial, seed=seed, model=target.name, at=datetime.now().isoformat(timespec="seconds"))
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    shown = row["status"] if row["credit"] is None else f"{row['credit']:.2f}"
                    print(f"  {number}/{len(todo)} {part} {row['id']} · {shown} · {row['seconds']:.1f}s", flush=True)
                    failures = failures + 1 if row["status"] == "failed" else 0
                    if failures == GIVE_UP_AFTER:
                        raise RuntimeError(f"{failures} requests failed in a row")
        session["status"] = "finished"
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError, RequestException) as exc:
        session["status"] = "startup_failed" if session["status"] == "starting" else "stopped"
        session["failure"] = type(exc).__name__
        # HTTP errors can carry a server's reply or a key, so keep only local messages.
        if type(exc) in (ValueError, RuntimeError, TimeoutError):
            session["failure"] += ": " + str(exc)[:240]
        print(f"  {session['status']}: {session['failure']}", flush=True)
    finally:
        if session["status"] in ("starting", "running"):
            session["status"] = "interrupted"
        session["ended"] = datetime.now().isoformat(timespec="seconds")
        save()
    rows = load_rows(path)
    if args.quick:
        bad = [f"{r['part']} {r['id']}: {r['detail']}" for r in rows if r["status"] in ("failed", "refused")]
        print(f"\nQuick check: {len(rows) - len(bad)} of {len(plan)} tasks got a reply. This is never scored.")
        print("\n".join("  " + line for line in bad))
        return
    result = score.summarize(rows)
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print("\n" + describe(result))
    if not result["complete"]:
        raise SystemExit(f"\nFinish it with: llm bench score --resume {output}")
    print("\nRun llm results to add it to the results page.")
