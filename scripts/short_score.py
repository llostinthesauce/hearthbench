"""The short score: twelve kinds of question, asked one, two or three times each.

This is a draft of score version 2. No model has run it yet, so the questions can still
change, nothing is frozen and the results page leaves these runs out.

A round asks one question of every kind. Later rounds use new numbers, so they narrow the
margin without asking anything twice. Every kind is worth the same.
"""
from __future__ import annotations

import inspect
import json
import os
import statistics
import subprocess
import time
import uuid
from datetime import datetime
from hashlib import sha256
from math import sqrt
from pathlib import Path

import bench_score
import bench_work
import daily_model
import model_policy
from requests import RequestException

service = bench_work.service

VERSION = "v2 draft"
SUITE = "short-draft"
SEED = "short-1"
ROUNDS = 2  # one is only a first look
MOST_ROUNDS = 3
REPLY_TOKENS = 16384  # per reply, thinking included
CONTEXT_TOKENS = 49152  # the long document plus a full reply
TIMEOUT_S = 2400  # long enough to use the whole reply limit at 7 tokens a second
TOOL_TURNS = 40
GIVE_UP_AFTER = 3  # failed requests in a row

GROUPS = {
    "Everyday work": {"records": "Adding up records", "changes": "Changing plans", "evidence": "What's proven",
                      "instructions": "Exact instructions"},
    "Code": {"trace": "Reading code", "bug": "Finding a bug", "machine": "State machines"},
    "Reasoning": {"counting": "Counting", "logic": "Logic"},
    "Tools and documents": {"tools": "Using tools", "agent": "Agent tasks", "document": "Long documents"},
}
KINDS = {kind: title for kinds in GROUPS.values() for kind, title in kinds.items()}
# From the existing agent suite, hardest first. One per round.
AGENTS = ("agent_local_config_recovery", "agent_doc_provenance", "agent_multi_file_synthesis")


# -- thinking ----------------------------------------------------------------


def thinking_levels(model: str) -> tuple[str, ...]:
    """The settings this model can really be tested at, highest last.

    A catalogued model has its level fixed by the server or its template, so asking for
    another would only mislabel the run. The rest have thinking on or off.
    """
    spec = daily_model.CATALOG.get(model)
    fixed = spec.levels if spec else tuple(filter(None, [model_policy.required_reasoning_effort(model)]))
    return fixed or ("off", "on")


def pick_thinking(model: str, wanted: str | None) -> str:
    levels = thinking_levels(model)
    if wanted in (None, *levels):
        return wanted or levels[-1]
    raise SystemExit(f"{model} can't be tested with thinking at {wanted}. On this machine it only runs at: "
                     f"{', '.join(levels)}.")


def set_thinking(client, level: str) -> None:
    if level in ("on", "off"):
        client.enable_thinking, client.reasoning_effort = level == "on", None
    else:
        client.enable_thinking, client.reasoning_effort = True, level


# -- asking ------------------------------------------------------------------


def use_tools(client, question) -> object:
    """Let the model work in the simulated shop until it reports back."""
    from evals.core import Case, Response
    from evals.offline.short_tests import TOOLS

    messages = [{"role": "user", "content": question.prompt}]
    total = Response(text="")
    for _ in range(TOOL_TURNS):
        reply = client.complete(Case(case_id=question.case_id, prompt="", messages=tuple(messages), tools=TOOLS))
        total.prompt_tokens += reply.prompt_tokens
        total.completion_tokens += reply.completion_tokens
        total.latency_s += reply.latency_s
        total.text, total.error, total.finish_reason = reply.text, reply.error, reply.finish_reason
        if reply.error or reply.finish_reason in ("length", "max_tokens") or not reply.tool_calls:
            return total
        said = {"role": "assistant", "content": reply.text or None, "tool_calls": [
            {"id": call["id"] or f"call_{len(messages)}_{index}", "type": "function",
             "function": {"name": call["name"], "arguments": call["raw_arguments"]}}
            for index, call in enumerate(reply.tool_calls)]}
        if reply.reasoning_content:
            said["reasoning_content"] = reply.reasoning_content
        messages.append(said)
        for call, sent in zip(reply.tool_calls, said["tool_calls"]):
            arguments = call["arguments"]
            result = question.shop.call(call["name"], arguments) if isinstance(arguments, dict) else {"error": "bad_arguments"}
            messages.append({"role": "tool", "tool_call_id": sent["id"], "name": call["name"], "content": json.dumps(result)})
    total.text, total.finish_reason = "", "too_many_turns"  # it never reported
    return total


def ask(client, kind: str, number: int, level: str) -> dict:
    """One question, graded, as the row to store."""
    from evals.agentic import eval as agent_eval
    from evals.core import Case
    from evals.offline import short_tests

    client.calls.clear()
    detail = ""
    if kind == "agent":
        (case,) = agent_eval.build_cases(agent_tasks=(AGENTS[number],), repeats=1)
        ((verdict, result),) = agent_eval.run_cases([case], client)
        # Breaking a rule it was given costs the whole task.
        checks = {"task": verdict.passed or (0.0 if "violated=" in verdict.detail else verdict.value)}
        name, detail = case.case_id, verdict.detail
    else:
        question = short_tests.build(kind, number, SEED)
        result = use_tools(client, question) if question.shop else client.complete(
            Case(case_id=question.case_id, prompt=question.prompt))
        checks, name = short_tests.grade(question, result.text), question.case_id
    status = bench_score.state(result.error, result.finish_reason)
    thought = sum(turn["reasoning_chars"] for turn in client.calls)
    if level == "off" and thought:
        raise RuntimeError("The server kept thinking after being told not to, so this wouldn't be a fair \"off\" run")
    return dict(kind=kind, round=number, id=name, status=status, checks=checks,
                credit=statistics.mean(map(float, checks.values())) if status == "ok" else 0.0,
                answer=result.text, detail=result.error[:200] or detail, finish=result.finish_reason,
                seconds=round(result.latency_s, 3), generated=result.completion_tokens,
                prompt_tokens=result.prompt_tokens, thinking_chars=thought, turns=list(client.calls))


# -- the arithmetic ----------------------------------------------------------


def summarize(rows: list[dict]) -> dict:
    """The score over every finished round. A round with a gap doesn't count yet."""
    done = {}
    for row in rows:
        if row["status"] in bench_score.score.FINISHED:
            done.setdefault((row["kind"], row["round"]), row)
    rounds = [number for number in range(MOST_ROUNDS) if all((kind, number) in done for kind in KINDS)]
    kept = [done[kind, number] for kind in KINDS for number in rounds]
    shares = {kind: statistics.mean(done[kind, number]["credit"] for number in rounds) for kind in KINDS} if rounds else {}
    margin = None
    if len(rounds) > 1:
        # How much the same kind of question varies between rounds. The two made-up misses
        # keep a perfect run from claiming no doubt at all.
        spread = sum((row["credit"] - shares[row["kind"]]) ** 2 for row in kept)
        variance = (spread + 2 * 0.25) / (len(KINDS) * (len(rounds) - 1) + 2)
        margin = 196 * sqrt(variance / len(kept))
    seconds, written = sum(row["seconds"] for row in rows), sum(row["generated"] or 0 for row in rows)
    return dict(
        score=100 * statistics.mean(shares.values()) if rounds else None, margin=margin, rounds=len(rounds),
        asked=len(done), kinds=shares,
        groups={group: statistics.mean(shares[kind] for kind in kinds) for group, kinds in GROUPS.items()} if rounds else {},
        cut_off=sum(row["status"] == "truncated" for row in done.values()),
        refused=sum(row["status"] == "refused" for row in done.values()),
        thought=any(row["thinking_chars"] for row in rows),
        seconds=seconds, generated=written, tokens_per_second=written / seconds if seconds else None)


def describe(result: dict, name: str, level: str) -> str:
    if not result["rounds"]:
        return f"No score yet: {result['asked']} of the {len(KINDS)} questions in the first round are answered."
    give = f", give or take {result['margin']:.0f}" if result["margin"] else " after one round, which is only a first look"
    lines = [f"Short score ({VERSION}): {result['score']:.0f} out of 100{give}", f"{name}, thinking {level}", ""]
    for group, kinds in GROUPS.items():
        lines.append(f"  {group:<24}{result['groups'][group]:>5.0%}")
        lines += [f"    {title:<22}{result['kinds'][kind]:>5.0%}" for kind, title in kinds.items()]
    lines += ["", f"  Cut off: {result['cut_off']}   Refused by the server: {result['refused']}",
              f"  Time: {result['seconds'] / 60:.0f} min   Tokens written: {result['generated']:,}   "
              f"Tokens a second, with reading: {result['tokens_per_second'] or 0:.0f}"]
    if level != "off" and not result["thought"]:
        lines.append("  The server never reported any thinking, so check that this model can think.")
    return "\n".join(lines)


def fingerprint() -> str:
    """Changes when a question, a grader or the way it's asked does, so a run can't mix two drafts."""
    from evals.agentic import local_tasks, runner, tasks, workspace
    from evals.offline import niah, short_tests

    code = [Path(module.__file__).read_text() for module in (short_tests, niah, local_tasks, runner, tasks, workspace)]
    code += [inspect.getsource(item) for item in (use_tools, ask, set_thinking)]
    return sha256("\n".join([*code, SEED, str(REPLY_TOKENS), *AGENTS]).encode()).hexdigest()


# -- running -----------------------------------------------------------------


def run(args, config: dict) -> None:
    manifest, output = None, args.resume and Path(args.resume).resolve()
    if output:
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("suite") != SUITE:
            raise SystemExit(f"{args.resume} isn't a short score run.")
    target = bench_work.route(config, args.model or (manifest or {}).get("selector"))
    if target.context < CONTEXT_TOKENS or target.output < REPLY_TOKENS:
        raise SystemExit(f"{target.name} is set up for {target.context:,} tokens of context and {target.output:,} per "
                         f"reply. The short score needs {CONTEXT_TOKENS:,} and {REPLY_TOKENS:,}.")
    level = pick_thinking(target.model, args.thinking or (manifest or {}).get("thinking"))
    rounds = args.rounds or (manifest or {}).get("rounds") or ROUNDS
    software = service.runtime_provenance()
    setup = dict(model=target.name, thinking=level, runtime=bench_score.runtime_of(target, config, software),
                 fingerprint=fingerprint())
    if manifest and (changed := [name for name in setup if manifest[name] != setup[name]]):
        raise SystemExit("Can't resume, because this has changed since the run started: " + ", ".join(changed))
    rows = bench_score.load_rows(output / "run-1.jsonl") if output else []
    answered = {(row["kind"], row["round"]) for row in rows if row["status"] in bench_score.score.FINISHED}
    todo = [(kind, number) for number in range(rounds) for kind in KINDS if (kind, number) not in answered]
    print(f"Short score ({VERSION}) · {target.name} · thinking {level} · {len(todo)} of {rounds * len(KINDS)} "
          "questions to ask", flush=True)
    if args.dry_run:
        for group, kinds in GROUPS.items():
            print(f"  {group:<22}{', '.join(kinds.values())}")
        print(f"  Up to {REPLY_TOKENS:,} tokens a reply, thinking included.")
        return
    if not manifest:
        output = Path(args.results_dir or service.ROOT / "results" / (
            time.strftime("short_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])).resolve()
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        manifest = dict(suite=SUITE, version=VERSION, selector=args.model, **setup, software=software, seed=SEED,
                        context=target.context, output=REPLY_TOKENS, timeout=TIMEOUT_S, sessions=[])
    manifest["rounds"] = rounds
    session = dict(started=datetime.now().isoformat(timespec="seconds"), status="starting")
    manifest["sessions"].append(session)
    print(output, flush=True)

    def save():
        temp = output / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(output / "manifest.json")

    save()
    try:
        key, _ = bench_work.credentials(config, target)
        log = Path(os.devnull) if key else output / f"server-{len(manifest['sessions'])}.log"
        with service.owned_server(target.command(args.config), target.url,
                                  {"Authorization": f"Bearer {key}"} if key else {}, log, model=target.model,
                                  startup_timeout=300) as pid:
            client = bench_work.VerifiedClient(target, pid, key, TIMEOUT_S, REPLY_TOKENS)
            set_thinking(client, level)
            session["status"] = "running"
            save()
            failures, began = 0, time.monotonic()
            with (output / "run-1.jsonl").open("a") as handle:
                for index, (kind, number) in enumerate(todo, 1):
                    if args.minutes and time.monotonic() - began >= args.minutes * 60:
                        session["status"] = "out of time"
                        break
                    row = ask(client, kind, number, level)
                    if row["status"] == "refused":  # make sure before counting it as wrong
                        row = ask(client, kind, number, level)
                    row.update(model=target.name, at=datetime.now().isoformat(timespec="seconds"))
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"  {index}/{len(todo)} round {number + 1} {KINDS[kind].lower()} · "
                          f"{row['credit']:.2f}{'' if row['status'] == 'ok' else ' ' + row['status']} · {row['seconds']:.0f}s",
                          flush=True)
                    failures = failures + 1 if row["status"] == "failed" else 0
                    if failures == GIVE_UP_AFTER:
                        raise RuntimeError(f"{failures} requests failed in a row")
        if session["status"] == "running":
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
    result = summarize(bench_score.load_rows(output / "run-1.jsonl"))
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print("\n" + describe(result, target.name, level))
    if result["asked"] < rounds * len(KINDS):
        raise SystemExit(f"\nCarry on with: llm bench score --draft --resume {output}")
