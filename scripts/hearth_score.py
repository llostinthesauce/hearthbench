"""The Hearthbench score: which tasks count, what each is worth, and how they add up.

A version is frozen. Its tasks, prompts, seeds, weights, reply limit and grading don't
change, so two v1 scores can be compared whenever they were run. Any change that could
move a score needs a new version, and versions are never ranked together.
"""
from __future__ import annotations

import inspect
import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "evals" / "fixtures" / "score_v1"

VERSION = "v1"
REPLY_TOKENS = 32768  # per reply, thinking included, for every model
CONTEXT_TOKENS = 65536  # the smallest context window that fits every task
TIMEOUT_S = 3600  # long enough to use the whole reply limit at 10 tokens a second

GROUPS = {
    "work": "Everyday work",
    "hard": "Hard problems",
    "tools": "Tools and agents",
    "challenge": "Challenge questions",
    "basics": "Basics",
}


@dataclass(frozen=True)
class Part:
    name: str
    title: str
    group: str
    weight: float  # points out of 100
    tasks: int
    sha256: str  # of every task in the part, including its answer key


PARTS = (
    Part("work", "Everyday work", "work", 25, 30, "51506804f2f759084e81f91c44d5e56def79f5527778aeece5215433fb7598af"),
    Part("hard", "Hard problems", "hard", 25, 15, "5458db140ce65cd2b9540b6caec09f91b0ada96058485e39a3dd02e752bcc3bc"),
    Part("agentic", "Agent tasks", "tools", 7, 8, "d3e6b1ca2bcd654e9a099bb2f7783359e9cf687f2dd4f269899a80231b32690c"),
    Part("tool_workflows", "Tool workflows", "tools", 5, 5, "668d2d43abac9724706fe25fd35a19df0c80d396e2e449b4de36e9f6366b4e18"),
    Part("toolcall", "Tool calls", "tools", 3, 23, "e7cdf0ca794686fd4949cfe771575f94d503899365f3bd976a88e7d7e42c9c71"),
    Part("tool_reasoning", "Same questions, no tools", "tools", 3, 5, "c81c2d58cb38f9307e85f6894914eb0f50a45e166ee6c7e93ecc0a6aa392ee36"),
    Part("tool_protocol", "Call format", "tools", 2, 3, "3583352fcdb6e05c6e2dd71f3b256cdc8c8f22e1f18d3cb2a6680595b5843107"),
    Part("challenge", "Challenge questions", "challenge", 15, 18, "50eb708b722db282fa57ce25612702603932fabb3feb30b8467db693d00564c4"),
    Part("reasoning_hard", "Reasoning", "basics", 3, 14, "15e5c4d24717ecd62821f4fe85a3a8b747a067f19c9e5e7b1d08cea7ae4314ce"),
    Part("grounding", "Grounding", "basics", 3, 12, "77fa65127cfd6a6d4f0b29d15c22f323ccc2d64f1b5d02d20b7816e62881bc06"),
    Part("longctx", "Long context", "basics", 3, 6, "e1f371ebd6d891e55879af4816d3239a31d865d0b8aa648e07f1de1cdcb4d29e"),
    Part("ifeval_local", "Instructions", "basics", 2, 12, "b384fc3103805e2ce1a8d23953e2de4679e24ae8b3b0b2c7dcb0ab4873a51940"),
    Part("niah", "Find a fact", "basics", 2, 15, "778d459ecc6431614bc1feb7c491444b1c162d00d92dd7a0d767db8da8923db4"),
    Part("determinism", "Same answer twice", "basics", 2, 8, "332921a9eb81df808a86b215bdc22cd369a2c762dd3f952893bae0ce9b8a09a5"),
)

# Grading code this version has used. A test fails when the current code isn't the last
# one here. If the change can't alter any grade, add its hash. If it can, start a new
# version instead.
GRADERS = (
    "a9c41fc30f4815e24f2585e49084febd61e076921a294d4179d44ec9a765888d",
    "f8d4698e373904a9abd9414dd352ad460f839bdaf2bcf34b54dc2741034463ab",  # one pattern made faster, matching the same text
)

HARD_AGENTS = ("agent_recover", "agent_scope_discipline", "agent_multi_file_synthesis", "agent_doc_provenance")
# The rest of the agent suite, so no task counts twice.
OTHER_AGENTS = ("agent_fix_ticket", "agent_state_retention", "agent_local_config_repair", "agent_local_config_recovery")

# Passed to each suite's own builder. Sizes and seeds are fixed here because the suites'
# defaults depend on the model or can change.
SUITE_OPTIONS = {
    "agentic": dict(agent_tasks=OTHER_AGENTS, repeats=2),
    "tool_workflows": dict(seed=20261204, repeats=1),
    "toolcall": {},
    "tool_reasoning": dict(seed=20261204, repeats=1),
    "tool_protocol": dict(limit=3),  # the other two are copies of tool call cases
    "reasoning_hard": dict(repeats=1),
    "grounding": {},
    "longctx": dict(contexts=(8192, 32768), seed=20260918),
    "ifeval_local": {},
    "niah": dict(contexts=(1024, 4096, 16384), seed=20260728),
    "determinism": dict(repeats=2),
}
WORK_SEEDS = (20261212, 20261213)
CHALLENGE_SEEDS = (0, 1, 2)


# -- the tasks ---------------------------------------------------------------


def tasks(name: str) -> list[tuple]:
    """(trial, seed, (id, category, prompt, sample)) for every task in a part."""
    import bench_work
    from evals.offline import hard_problems
    from evals.registry import EVALS

    if name == "work":
        return [(trial, seed, _freeze(task)) for trial, seed in enumerate(WORK_SEEDS) for task in bench_work.tasks(seed)]
    if name == "challenge":
        return [(trial, seed, task) for trial, seed in enumerate(CHALLENGE_SEEDS)
                for task in bench_work.challenge_tasks(seed)]
    if name == "hard":
        items = [*EVALS["agentic"].build_cases(agent_tasks=HARD_AGENTS, repeats=1), *hard_problems.problems()]
    else:
        items = EVALS[name].build_cases(**SUITE_OPTIONS[name])
    return [(0, 0, (item.case_id, name, item.prompt, item)) for item in items]


def _freeze(task: tuple) -> tuple:
    """One Pi project asks about two of this repo's own scripts. Use the copies kept for this version."""
    case_id, category, prompt, sample = task
    if case_id != "pi_repository":
        return task
    copies = {path.name.removesuffix(".txt"): path.read_text() for path in FROZEN.glob("*.py.txt")}
    if len(copies) != 2 or not copies.keys() <= sample["files"].keys():
        raise ValueError(f"Unexpected files in {FROZEN}")
    return case_id, category, prompt, {**sample, "files": {**sample["files"], **copies}}


def _content(task: tuple) -> dict:
    """Everything that defines a task: the wording, tools, files and answer key."""
    from evals.agentic.tasks import by_id
    from evals.core import Case

    case_id, category, prompt, sample = task
    data = dict(id=case_id, category=category, prompt=prompt)
    if isinstance(sample, Case):
        data["case"] = asdict(sample)
        del data["case"]["max_tokens"]  # REPLY_TOKENS replaces it
        if "task_id" in sample.meta:
            agent = by_id(sample.meta["task_id"])
            data["agent"] = dict(fixture=agent.fixture, tools=agent.tools, limits=asdict(agent.limits))
    elif isinstance(sample, dict):
        data["project"] = sample
    else:
        data["key"] = sample.key if hasattr(sample, "key") else sample.rubric
    return data


def fingerprint(planned: list[tuple]) -> str:
    listed = [[trial, seed, _content(task)] for trial, seed, task in planned]
    return sha256(json.dumps(listed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def graders() -> str:
    """One hash over the code that turns a reply into a grade, or sets how the model is asked."""
    import bench_score
    import bench_work
    import work_pi
    import work_report
    from evals import core
    from evals.agentic import eval as agent_eval, runner, tasks as agent_tasks, workspace
    from evals.datasets import challenge
    from evals.offline import (challenge_tools, determinism, grounding, hard_problems, ifeval_local, longctx, niah,
                               reasoning_hard, tool_diagnostics, tool_workflows, toolcall, work_samples)

    pieces = [Path(module.__file__).read_text() for module in (
        agent_eval, runner, agent_tasks, workspace, challenge, challenge_tools, determinism, grounding, hard_problems,
        ifeval_local, longctx, niah, reasoning_hard, tool_diagnostics, tool_workflows, toolcall, work_samples)]
    pieces += [inspect.getsource(item) for item in (
        core._parse_tool_calls, work_pi.grade, bench_work.workflow_grade, bench_work.evaluate,
        work_report.challenge_review, bench_score.ask, bench_score.state, bench_score.think_hard, credit_of, settle,
        summarize)]
    return sha256("\n".join(pieces).encode()).hexdigest()


def tasks_sha() -> str:
    """Identifies the version: every part's tasks and weight, and the reply limit."""
    return sha256(json.dumps([VERSION, REPLY_TOKENS, *(asdict(part) for part in PARTS)], sort_keys=True).encode()).hexdigest()


# -- the arithmetic ----------------------------------------------------------

FINISHED = ("ok", "truncated", "refused")


def credit_of(part: str, value: float | None, passed: bool | None) -> float:
    """Credit for a reply that arrived whole.

    Everyday work earns the share of its checks that passed. Elsewhere an answer is right
    or it isn't. Challenge questions and the two workflow suites accept right values in the
    wrong wrapper, because format is reported on its own.
    """
    if part == "work":
        return float(value or 0)
    if part in ("challenge", "tool_workflows", "tool_reasoning"):
        return float(value == 1)
    return float(bool(passed))


def settle(rows: list[dict]) -> list[dict]:
    """One graded row per task. Failed requests are left out.

    Stability can only be graded once both repeats are in. The first repeat is what the
    second is compared with, so it earns nothing itself.
    """
    done: dict[tuple, dict] = {}
    for row in rows:
        if row["status"] in FINISHED:
            done.setdefault((row["part"], row["trial"], row["id"]), row)
    first = {row["id"].removesuffix("_r0"): row for row in done.values()
             if row["part"] == "determinism" and row["id"].endswith("_r0")}
    graded = []
    for row in done.values():
        credit = row["credit"] if row["status"] == "ok" else 0.0  # cut off, or refused by the server
        if row["part"] == "determinism":
            other = first.get(row["id"].rpartition("_r")[0])
            if other is None or other is row:
                continue
            both = row["status"] == other["status"] == "ok"
            credit = float(both and bool(row["answer"].strip()) and row["answer"] == other["answer"])
        graded.append({**row, "credit": credit})
    return graded


def summarize(rows: list[dict], parts: tuple[Part, ...] = PARTS) -> dict:
    """The score, its margin and the breakdown. An unfinished run gets no score."""
    graded = settle(rows)
    credits: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in graded:
        # Everyday work has six groups of different sizes that count equally.
        credits[row["part"]][row["category"] if row["part"] == "work" else ""].append(row["credit"])
    shares, variance = {}, 0.0
    for part in parts:
        groups = credits.get(part.name, {})
        if groups:
            shares[part.name] = statistics.mean(statistics.mean(values) for values in groups.values())
        for values in groups.values():
            # Two extra passes and two extra misses, so a perfect part still admits some doubt.
            n = len(values) + 4
            p = (sum(values) + 2) / n
            variance += (part.weight / len(groups)) ** 2 * p * (1 - p) / n
    finished = {(r["part"], r["trial"], r["id"]) for r in rows if r["status"] in FINISHED}
    done = {part.name: sum(key[0] == part.name for key in finished) for part in parts}
    whole = {part.name for part in parts if done[part.name] == part.tasks}
    complete = len(whole) == len(parts)
    groups = {}
    for group in GROUPS:
        members = [part for part in parts if part.group == group]
        groups[group] = (sum(p.weight * shares[p.name] for p in members) / sum(p.weight for p in members)
                         if members and all(p.name in whole for p in members) else None)
    return dict(
        complete=complete, finished=sum(done.values()), planned=sum(part.tasks for part in parts),
        score=sum(part.weight * shares[part.name] for part in parts) if complete else None,
        margin=1.96 * sqrt(variance) if complete else None,
        groups=groups,
        parts={part.name: dict(share=shares.get(part.name), done=done[part.name], tasks=part.tasks,
                               credit=sum(r["credit"] for r in graded if r["part"] == part.name),
                               graded=sum(r["part"] == part.name for r in graded)) for part in parts},
        cut_off=sum(r["status"] == "truncated" for r in graded),
        refused=sum(r["status"] == "refused" for r in graded),
        format_misses=sum(r["credit"] == 1 and r.get("exact") is False for r in graded),
        seconds=sum(r["seconds"] for r in rows),
        median_s=statistics.median(r["seconds"] for r in graded) if graded else None,
        prompt_tokens=sum(r["prompt_tokens"] or 0 for r in rows), generated=sum(r["generated"] or 0 for r in rows),
    )
