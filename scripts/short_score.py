"""Score version 2: twelve kinds of question, asked up to three times each, at every thinking level.

It's frozen: a change that could move a score belongs in version 3.

A round asks one question of every kind. Later rounds use new numbers, so they narrow the
margin without asking anything twice. Every kind is worth the same. Each thinking level gets
the same questions and its own score.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from math import sqrt
from pathlib import Path

import bench_score
import bench_work
import model_policy
from requests import RequestException

service = bench_work.service

VERSION = "v2"
SUITE = "short"
SUITES = (SUITE, "short-draft")  # the first runs used the second name
SEED = "short-1"
ROUNDS = 3  # one is only a first look
REPLY_TOKENS = 16384  # per reply, thinking included
CONTEXT_TOKENS = 49152  # the long document plus a full reply
TIMEOUT_S = 2400  # long enough to use the whole reply limit at 7 tokens a second
TOOL_TURNS = 40
GIVE_UP_AFTER = 3  # failed requests in a row

# Every fingerprint whose runs count as this version, newest last. Add one only when no grade can change.
FINGERPRINTS = (
    "f12322063bdaa9769de1d8d6b82f3a13e04a2912fee6acd872781568a8cca873",  # graded again by `regrade`
    "90cc44427882d72a2e61e78a9598a09aab24dd3eb982c1421a84c57a7ed4c6e7",
)
ARITHMETIC = "97af10d982929a57eddc17de97c46c221ad6c1715c7c831954f4973798ae9f8b"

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

# Level: (enable_thinking, reasoning_effort) to send. From each model card and chat template,
# lowest first. The templates raise an error on any level that isn't theirs.
LEVELS = (
    (r"qwen4", {"off": (False, "off"), "low": (True, "low"), "high": (True, "high"), "xhigh": (True, "xhigh")}),
    (r"qwen3[._]8-27b", {"off": (False, None), "low": (True, "low"), "medium": (True, "medium"),
                         "xhigh": (True, "xhigh")}),
    (r"muse-glimmer-1[._]5", {level: (True, level) for level in ("low", "medium", "high", "xhigh")}),
)
SWITCH = {"off": (False, None), "on": (True, None)}  # everything else, such as Gemma 4
# These cards ask for other sampling with thinking off. The server already uses the thinking settings.
OFF_SAMPLING = ((r"qwen4", "qwen4_nonthinking_card"), (r"qwen3[._]8-27b", "qwen38_nonthinking_card"))
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")


def _match(table, model: str):
    return next((value for pattern, value in table if re.match(pattern, model, re.I)), None)


def levels_of(model: str) -> dict[str, tuple]:
    return _match(LEVELS, model) or SWITCH


def pick_levels(model: str, wanted: str | None) -> list[str]:
    """Every level the model has, or the ones asked for, lowest first."""
    have = list(levels_of(model))
    asked = have if wanted in (None, "all") else [level.strip() for level in wanted.split(",")]
    if missing := [level for level in asked if level not in have]:
        raise SystemExit(f"{model} has no thinking level called {', '.join(missing)}. It has: {', '.join(have)}.")
    return [level for level in have if level in asked]


def set_thinking(client, model: str, level: str) -> None:
    client.enable_thinking, client.reasoning_effort = levels_of(model)[level]
    recipe = _match(OFF_SAMPLING, model) if level == "off" else None
    sampling = model_policy.load_catalog()["sampling_recipes"][recipe]["sampling"] if recipe else {}
    client.extra = {name: sampling[name] for name in SAMPLING if name in sampling}


def check_levels(client, target, model: str, levels: list[str]) -> None:
    """Stop before asking anything if the server would treat two levels the same.

    llama.cpp can show the prompt it would build. oMLX can't, so there the amount of
    thinking at each level is the sign to look at.
    """
    if target.backend != "llamacpp":
        return
    seen = {}
    for level in levels:
        thinking, effort = levels_of(model)[level]
        chosen = {"enable_thinking": thinking, **({"reasoning_effort": effort} if effort else {})}
        with service.local_request(
            "POST", target.url.removesuffix("/v1") + "/apply-template", timeout=30, allow_redirects=False,
            json={"messages": [{"role": "user", "content": "Hi"}], **chosen, "chat_template_kwargs": chosen},
        ) as response:
            response.raise_for_status()
            prompt = response.json()["prompt"]
        if prompt in seen:
            raise RuntimeError(f"The server builds the same prompt for {seen[prompt]} and {level}, so it's ignoring the level")
        seen[prompt] = level


@contextmanager
def unlocked(target, config: dict, config_path: Path):
    """The command for a server that lets each request pick the thinking level.

    Everyday serving can hold a model at one level. A test server doesn't, and nothing about
    everyday serving changes: oMLX gets a private copy of its settings, deleted afterwards.
    """
    command = target.command(config_path)
    if target.backend != "omlx":
        yield [*command, "--request-thinking"]
        return
    base = Path(config["serving"]["omlx"]["base_path"])
    settings = json.loads((base / "settings.json").read_text())
    models = json.loads((base / "model_settings.json").read_text())
    models["models"][target.artifact].pop("forced_ct_kwargs", None)
    where = settings.setdefault("model", {})
    if not where.get("model_dirs") and not where.get("model_dir"):
        where["model_dir"] = str(base / "models")
    with tempfile.TemporaryDirectory(prefix="hearthbench-") as folder:  # only this user can open it
        for name, data in (("settings.json", settings), ("model_settings.json", models)):
            with os.fdopen(os.open(Path(folder) / name, os.O_WRONLY | os.O_CREAT, 0o600), "w") as handle:
                json.dump(data, handle)
        yield [*command, "--omlx-base-path", folder]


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
    return dict(level=level, kind=kind, round=number, id=name, status=status, checks=checks,
                credit=statistics.mean(map(float, checks.values())) if status == "ok" else 0.0,
                answer=result.text, detail=result.error[:200] or detail, finish=result.finish_reason,
                seconds=round(result.latency_s, 3), generated=result.completion_tokens,
                prompt_tokens=result.prompt_tokens, thinking_chars=thought,
                kept_thinking=level == "off" and thought > 0, turns=list(client.calls))


# -- the arithmetic ----------------------------------------------------------


def regrade(row: dict) -> dict:
    """The row under today's rules. The stored answer stays as it was.

    One agent task asks for a single try at an outdated edit. A try that came late used to count as a
    second one, which cost the whole task. Now it only misses the points for doing it first.
    """
    from evals.agentic.local_tasks import STALE_ANCHOR

    if row["kind"] != "agent" or "violated=did_not_retry_stale_anchor" not in row["detail"].split(" · "):
        return row
    tries = sum(call["name"] == "apply_patch" and (call.get("arguments") or {}).get("find") == STALE_ANCHOR
                for turn in row["turns"] for call in turn.get("tools") or [])
    if tries > 1:
        return row
    passed, total = map(int, row["detail"].split(" ")[0].split("/"))
    return {**row, "credit": passed / total, "regraded": True}


def summarize(rows: list[dict]) -> dict:
    """One level's score over every finished round. A round with a gap doesn't count yet."""
    done = {}
    for row in rows:
        if row["status"] in bench_score.score.FINISHED:
            done.setdefault((row["kind"], row["round"]), row)
    rounds = [number for number in range(ROUNDS) if all((kind, number) in done for kind in KINDS)]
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
        kept_thinking=sum(row["kept_thinking"] for row in rows),
        thinking=sum(row["thinking_chars"] for row in rows) / len(rows) if rows else 0,
        seconds=seconds, generated=written, tokens_per_second=written / seconds if seconds else None)


def describe(results: dict[str, dict], name: str) -> str:
    """Every level side by side."""
    def row(title, cell):
        return f"  {title:<24}" + "".join(f"{cell(result):>10}" for result in results.values())

    def scored(cell):
        return lambda result: cell(result) if result["rounds"] else "-"

    lines = [f"Hearthbench score {VERSION} for {name}", "", f"  {'Thinking':<24}" + "".join(f"{level:>10}" for level in results),
             row("Score", scored(lambda r: f"{r['score']:.0f}")),
             row("Give or take", lambda r: f"{r['margin']:.0f}" if r["margin"] else "-"),
             row("Rounds finished", lambda r: r["rounds"]), ""]
    for group, kinds in GROUPS.items():
        lines.append(row(group, scored(lambda r, group=group: f"{r['groups'][group]:.0%}")))
        lines += [row("  " + title, scored(lambda r, kind=kind: f"{r['kinds'][kind]:.0%}")) for kind, title in kinds.items()]
    lines += ["", row("Minutes", lambda r: f"{r['seconds'] / 60:.0f}"),
              row("Tokens a second", lambda r: f"{r['tokens_per_second'] or 0:.0f}"),
              row("Thinking per question", lambda r: f"{r['thinking']:,.0f}"), row("Cut off", lambda r: r["cut_off"]),
              row("Refused", lambda r: r["refused"]), "", "  Thinking is in characters. Tokens a second include reading the prompt."]
    if kept := results.get("off", {}).get("kept_thinking"):
        lines.append(f"  With thinking off, {kept} answers still had some, so that column may not be a fair \"off\".")
    if any(level != "off" and result["asked"] and not result["thinking"] for level, result in results.items()):
        lines.append("  A level showed no thinking at all, so check that the server passes the setting on.")
    if any(result["rounds"] == 1 for result in results.values()):
        lines.append("  One round is only a first look.")
    return "\n".join(lines)


def fingerprint() -> str:
    """Changes when a question, a grader or the way it's asked does, so a run can't mix two versions."""
    from evals.agentic import local_tasks, runner, tasks, workspace
    from evals.offline import niah, short_tests

    code = [Path(module.__file__).read_text() for module in (short_tests, niah, local_tasks, runner, tasks, workspace)]
    code += [inspect.getsource(item) for item in (use_tools, ask, set_thinking)]
    return sha256("\n".join([*code, SEED, str(REPLY_TOKENS), *AGENTS, repr((LEVELS, OFF_SAMPLING))]).encode()).hexdigest()


def arithmetic() -> str:
    """Changes when the code that turns graded answers into a score does."""
    from evals import core
    from evals.agentic import eval as agent_eval

    code = [Path(agent_eval.__file__).read_text()]
    code += [inspect.getsource(item) for item in (core._parse_tool_calls, bench_score.state, regrade, summarize)]
    return sha256("\n".join([*code, repr(GROUPS), str(ROUNDS)]).encode()).hexdigest()


# -- running -----------------------------------------------------------------


def run(args, config: dict) -> None:
    manifest, output = None, args.resume and Path(args.resume).resolve()
    if output:
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("suite") not in SUITES:
            raise SystemExit(f"{args.resume} isn't a version 2 run.")
    target = bench_work.route(config, args.model or (manifest or {}).get("selector"))
    if target.context < CONTEXT_TOKENS or target.output < REPLY_TOKENS:
        raise SystemExit(f"{target.name} is set up for {target.context:,} tokens of context and {target.output:,} per "
                         f"reply. Version 2 needs {CONTEXT_TOKENS:,} and {REPLY_TOKENS:,}.")
    build = Path(target.artifact).name
    # Resuming with another level adds it to the run.
    already = (manifest or {}).get("levels", [])
    levels = pick_levels(build, ",".join([*already, args.thinking]) if already and args.thinking not in (None, "all")
                         else args.thinking or ",".join(already) or None)
    rounds = args.rounds or (manifest or {}).get("rounds") or ROUNDS
    software = service.runtime_provenance()
    setup = dict(model=target.name, runtime=bench_score.runtime_of(target, config, software),
                 fingerprint=fingerprint())
    if manifest and (changed := [name for name in setup if manifest[name] != setup[name]]):
        raise SystemExit("Can't resume, because this has changed since the run started: " + ", ".join(changed))
    rows = bench_score.load_rows(output / "run-1.jsonl") if output else []
    answered = {(row["level"], row["kind"], row["round"]) for row in rows if row["status"] in bench_score.score.FINISHED}
    # A whole round at every level before the next round, so stopping early still compares them fairly.
    todo = [item for number in range(rounds) for level in levels for kind in KINDS
            if (item := (level, kind, number)) not in answered]
    planned = rounds * len(levels) * len(KINDS)
    print(f"Hearthbench score {VERSION} · {target.name} · thinking {', '.join(levels)} · {len(todo)} of {planned} "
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
    manifest.update(rounds=rounds, levels=levels)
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
        with (unlocked(target, config, args.config) as command,
              service.owned_server(command, target.url, {"Authorization": f"Bearer {key}"} if key else {}, log,
                                   model=target.model, startup_timeout=300) as pid):
            client = bench_work.VerifiedClient(target, pid, key, TIMEOUT_S, REPLY_TOKENS)
            check_levels(client, target, build, levels)
            session["status"] = "running"
            save()
            failures, began = 0, time.monotonic()
            with (output / "run-1.jsonl").open("a") as handle:
                for index, (level, kind, number) in enumerate(todo, 1):
                    if args.minutes and time.monotonic() - began >= args.minutes * 60:
                        session["status"] = "out of time"
                        break
                    set_thinking(client, build, level)
                    row = ask(client, kind, number, level)
                    if row["status"] == "refused":  # make sure before counting it as wrong
                        row = ask(client, kind, number, level)
                    row.update(model=target.name, at=datetime.now().isoformat(timespec="seconds"))
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"  {index}/{len(todo)} round {number + 1} · {level} · {KINDS[kind].lower()} · "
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
    rows = bench_score.load_rows(output / "run-1.jsonl")
    results = {level: summarize([row for row in rows if row["level"] == level]) for level in levels}
    (output / "score.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n" + describe(results, target.name))
    if sum(result["asked"] for result in results.values()) < planned:
        raise SystemExit(f"\nCarry on with: llm bench score --v2 --resume {output}")
