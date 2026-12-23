"""The Hearthbench score: a frozen task set, honest arithmetic and safe resuming."""
from __future__ import annotations

import json
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_score
import bench_work
import hearth_score as score
from evals.core import Response
from evals.datasets import challenge, fetch
from evals.offline import hard_problems

CACHED = all((fetch.CACHE_DIR / f"challenge-v1-{name}.json").exists() for name in challenge.SOURCES)
OFFLINE = [part for part in score.PARTS if part.name != "challenge"]


def rows(share=1.0, **override):
    """A finished run in which the first `share` of each part's tasks earned full credit."""
    result = []
    for part in score.PARTS:
        for index in range(part.tasks):
            good = index < share * part.tasks
            row = dict(part=part.name, id=f"{part.name}_{index}", trial=0, category=part.name, status="ok",
                       credit=float(good), exact=good, answer="x", seconds=1.0, generated=10, prompt_tokens=5)
            if part.name == "work":
                row["category"] = f"group{index % 6}"
            if part.name == "determinism":
                row.update(id=f"determinism_{index // 2}_r{index % 2}", credit=0.0,
                           answer="same" if good or index % 2 == 0 else "other")
            result.append({**row, **override.get(part.name, {})})
    return result


# -- frozen ------------------------------------------------------------------


@pytest.mark.parametrize("part", OFFLINE, ids=lambda part: part.name)
def test_the_tasks_are_still_this_versions(part):
    listed = score.tasks(part.name)
    assert len(listed) == part.tasks
    assert score.fingerprint(listed) == part.sha256, (
        f"{part.title} changed. A score version is frozen, so put the change in a new version.")


@pytest.mark.skipif(not CACHED, reason="needs llm bench challenge --fetch")
def test_the_challenge_questions_are_still_this_versions():
    (part,) = [part for part in score.PARTS if part.name == "challenge"]
    listed = score.tasks("challenge")
    assert (len(listed), score.fingerprint(listed)) == (part.tasks, part.sha256)


def test_the_grading_code_is_accounted_for():
    assert score.graders() == score.GRADERS[-1], (
        "Grading code changed. If no grade can change, add the new hash to GRADERS. Otherwise start a new version.")


def test_a_changed_word_key_or_tool_changes_the_fingerprint():
    listed = score.tasks("hard")
    before = score.fingerprint(listed)
    trial, seed, (case_id, category, prompt, sample) = listed[-1]
    for changed in ((case_id, category, prompt + " ", sample),
                    (case_id, category, prompt, hard_problems.Problem(case_id, "code", prompt, sample.key + 1))):
        assert score.fingerprint([*listed[:-1], (trial, seed, changed)]) != before


def test_a_run_is_refused_when_the_tasks_are_not_this_versions(monkeypatch):
    monkeypatch.setattr(score, "PARTS", (score.Part("grounding", "Grounding", "basics", 100, 12, "0" * 64),))
    with pytest.raises(SystemExit, match="wouldn't be comparable"):
        bench_score.planned_tasks()


def test_weights_add_up_and_the_original_three_groups_lead():
    assert sum(part.weight for part in score.PARTS) == 100
    totals = {group: sum(p.weight for p in score.PARTS if p.group == group) for group in score.GROUPS}
    assert totals == dict(work=25, hard=25, tools=20, challenge=15, basics=15)


def test_no_task_is_counted_in_two_parts():
    seen = {}
    for part in OFFLINE:
        for _, _, (_, _, prompt, sample) in score.tasks(part.name):
            # Some prompts are empty because the task starts partway through a conversation.
            key = json.dumps([prompt, getattr(sample, "messages", ())])
            assert seen.setdefault(key, part.name) == part.name, prompt[:80]


def test_the_repository_audit_reads_the_frozen_copies():
    (task,) = [task for trial, _, task in score.tasks("work") if task[0] == "pi_repository" and trial == 0]
    for name in ("benchmark_profiles.py", "bench_profile_api.py"):
        assert task[3]["files"][name] == (score.FROZEN / f"{name}.txt").read_text()


# -- arithmetic --------------------------------------------------------------


def test_full_marks_is_100_and_nothing_right_is_0():
    best, worst = score.summarize(rows(1.0)), score.summarize(rows(0.0))
    assert best["complete"] and best["score"] == pytest.approx(100) and set(best["groups"].values()) == {1.0}
    assert worst["score"] == pytest.approx(0)
    assert best["margin"] > 0, "a perfect run of a finite test still has some doubt"


@pytest.mark.parametrize("part", score.PARTS, ids=lambda part: part.name)
def test_each_part_is_worth_exactly_its_weight(part):
    missed = {part.name: dict(credit=0.0, answer="")}
    assert score.summarize(rows(1.0, **missed))["score"] == pytest.approx(100 - part.weight)


def test_everyday_work_groups_count_equally_whatever_their_size():
    run = [row for row in rows(1.0) if row["part"] != "work"]
    sizes = [10, 4, 4, 4, 4, 4]
    run += [dict(part="work", id=f"w{group}_{i}", trial=0, category=f"g{group}", status="ok", credit=float(group != 0),
                 exact=True, answer="x", seconds=1.0, generated=1, prompt_tokens=1)
            for group, size in enumerate(sizes) for i in range(size)]
    assert score.summarize(run)["parts"]["work"]["share"] == pytest.approx(5 / 6)


@pytest.mark.parametrize("status", ["truncated", "refused"])
def test_a_cut_off_or_refused_task_counts_as_wrong(status):
    run = rows(1.0)
    target = next(row for row in run if row["part"] == "hard")
    target.update(status=status, credit=None, exact=None)
    result = score.summarize(run)
    assert result["complete"] and result["score"] == pytest.approx(100 - 25 / 15)
    assert (result["cut_off"], result["refused"]) == ((1, 0) if status == "truncated" else (0, 1))


def test_a_failed_request_leaves_the_run_without_a_score():
    run = rows(1.0)
    next(row for row in run if row["part"] == "hard").update(status="failed", credit=None)
    result = score.summarize(run)
    assert result["score"] is None and result["margin"] is None and not result["complete"]
    assert result["finished"] == result["planned"] - 1
    assert result["groups"]["hard"] is None and result["groups"]["work"] == 1.0
    assert "No score: 173 of 174" in bench_score.describe(result)


def test_a_retry_fills_a_gap_but_never_replaces_an_answer():
    failed = dict(part="hard", id="hard_0", trial=0, category="hard", status="failed", credit=None, answer="",
                  seconds=1.0, generated=0, prompt_tokens=0)
    run = rows(0.0)
    run.insert(0, failed)
    assert score.summarize(run)["complete"]
    run.append(dict(run[[r["id"] for r in run].index("hard_0", 1)], credit=1.0))
    assert score.summarize(run)["parts"]["hard"]["credit"] == 0


def test_stability_grades_only_the_second_answer():
    part = [row for row in rows(1.0) if row["part"] == "determinism"]
    part[1]["answer"] = "different"
    part[2]["answer"] = part[3]["answer"] = " "  # two empty replies aren't a stable answer
    graded = score.settle(part)
    assert [row["id"] for row in graded] == [f"determinism_{i}_r1" for i in range(4)]
    assert [row["credit"] for row in graded] == [0.0, 0.0, 1.0, 1.0]


def test_right_answers_in_the_wrong_format_keep_credit_and_are_reported():
    assert score.credit_of("tool_workflows", 1.0, False) == 1.0
    assert score.credit_of("challenge", 0.75, None) == 0.0
    assert score.credit_of("work", 0.75, None) == 0.75
    assert score.credit_of("agentic", 1.0, False) == 0.0, "every outcome met, but a rule was broken"
    run = rows(1.0)
    next(row for row in run if row["part"] == "challenge")["exact"] = False
    assert score.summarize(run)["format_misses"] == 1


# -- running -----------------------------------------------------------------


@pytest.mark.parametrize("error,finish,expected", [
    ("", "stop", "ok"), ("", "tool_calls", "ok"), ("", "length", "truncated"), ("", "", "failed"),
    ("http_400: tool_choice isn't supported", "", "refused"), ("http_503: loading", "", "failed"),
    ("http_401: key", "", "failed"), ("unreachable: timed out", "", "failed"), ("Pi timeout", "", "failed")])
def test_only_a_clear_refusal_counts_against_the_model(error, finish, expected):
    assert bench_score.state(error, finish) == expected


class Client:
    """Stands in for a served model. `reply` maps a case to a Response."""

    def __init__(self, reply):
        self.reply, self.calls, self.server_sampling, self.sampling = reply, [], True, []

    def complete(self, case):
        self.sampling.append((case.case_id, self.server_sampling))
        return self.reply(case)

    def verify(self):
        pass


def test_each_part_uses_its_own_grader():
    client = Client(lambda case: Response("[1]", finish_reason="stop", completion_tokens=3))
    problem = hard_problems.problems()[0]
    row = bench_score.ask(client, "hard", (problem.case_id, "hard", problem.prompt, problem), {}, "")
    assert (row["status"], row["credit"], row["exact"]) == ("ok", 0.0, False)
    client.reply = lambda case: Response(json.dumps(problem.key), finish_reason="stop")
    assert bench_score.ask(client, "hard", (problem.case_id, "hard", problem.prompt, problem), {}, "")["credit"] == 1.0
    (_, _, task), *_ = score.tasks("niah")
    row = bench_score.ask(client, "niah", task, {}, "")
    assert row["credit"] == 0.0 and row["part"] == "niah"


def test_only_the_stability_check_overrides_the_models_own_sampling():
    client = Client(lambda case: Response("same", finish_reason="stop"))
    for name in ("determinism", "grounding"):
        (_, _, task), *_ = score.tasks(name)
        bench_score.ask(client, name, task, {}, "")
    assert [own for _, own in client.sampling] == [False, True] and client.server_sampling


def test_thinking_is_always_at_its_highest_setting_and_the_same_in_pi():
    for name, effort in (("gemma-4-E4B-it-MLX-4bit", None), ("qwen4-35b-oq6e", "xhigh")):
        route = bench_work.Route("mlx", name, name, 65536, 32768, 18088)
        client = bench_work.VerifiedClient(route, 1, "", 10, score.REPLY_TOKENS)
        bench_score.think_hard(client)
        assert client.enable_thinking is True and client.reasoning_effort == effort and client.pi_thinking == "xhigh"


def test_every_reply_gets_the_same_limit_whatever_the_route_allows(monkeypatch):
    sent = []
    monkeypatch.setattr(bench_work.VerifiedClient, "verify", lambda self: None)
    monkeypatch.setattr(bench_work.EvalClient, "complete", lambda self, case: sent.append(case.max_tokens) or Response("x"))
    route = bench_work.Route("llamacpp", "a.gguf", "a.gguf", 262144, 65536, 18088)
    for budget in (None, score.REPLY_TOKENS):
        bench_work.VerifiedClient(route, 1, "", 10, budget).complete(bench_work.Case("id", "hi", max_tokens=16))
    assert sent == [65536, 32768]


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """The real runner around a two-task version, with no server."""
    parts = (score.Part("hard", "Hard problems", "hard", 60, 2, ""), score.Part("niah", "Find a fact", "basics", 40, 1, ""))
    plan = [("hard", 0, 0, ("a", "hard", "", None)), ("hard", 0, 0, ("b", "hard", "", None)),
            ("niah", 0, 0, ("c", "niah", "", None))]
    asked = []
    outcomes = {}

    def ask(client, part, task, config, pi_key):
        asked.append(task[0])
        queue = outcomes.get(task[0], ["ok"])
        status = queue.pop(0) if len(queue) > 1 else queue[0]
        return dict(part=part, id=task[0], category=part, status=status, credit=1.0 if status == "ok" else None,
                    exact=True, answer="x", detail="", seconds=1.0, generated=1, prompt_tokens=1)

    monkeypatch.setattr(score, "PARTS", parts)
    monkeypatch.setattr(score.summarize, "__defaults__", (parts,))
    monkeypatch.setattr(bench_score, "planned_tasks", lambda quick: plan[:1] if quick else plan)
    monkeypatch.setattr(bench_score, "ask", ask)
    monkeypatch.setattr(bench_score, "measure_speed", lambda client, key: dict(status="ok"))
    monkeypatch.setattr(bench_score.shutil, "which", lambda name: name)
    monkeypatch.setattr(bench_score.service, "runtime_provenance", lambda: {"runtimes": {"mlx": "1"}})
    monkeypatch.setattr(bench_score.service, "owned_server", lambda *a, **k: nullcontext(1))
    monkeypatch.setattr(bench_work.VerifiedClient, "verify", lambda self: None)
    monkeypatch.setattr(bench_work, "route", lambda config, selector: bench_work.Route(
        "llamacpp", selector, selector, 65536, 32768, 18088))

    def run(**options):
        bench_score.run(Namespace(**{**dict(model="m.gguf", quick=False, resume=None, results_dir=tmp_path / "run",
                                            dry_run=False, config=tmp_path), **options}), {})

    return Namespace(run=run, asked=asked, outcomes=outcomes, folder=tmp_path / "run")


def saved(harness, name):
    return json.loads((harness.folder / name).read_text())


def test_a_whole_run_saves_its_setup_and_score(harness):
    harness.run()
    assert harness.asked == ["a", "b", "c"]
    assert saved(harness, "score.json")["score"] == pytest.approx(100)
    manifest = saved(harness, "manifest.json")
    assert manifest["suite"] == "score-v1" and manifest["sessions"][0]["status"] == "finished"
    assert (manifest["tasks_sha256"], manifest["graders_sha256"]) == (score.tasks_sha(), score.graders())


def test_resuming_asks_only_what_failed(harness):
    harness.outcomes["b"] = ["failed", "ok"]
    with pytest.raises(SystemExit, match="Finish it with"):
        harness.run()
    assert saved(harness, "score.json")["score"] is None
    harness.asked.clear()
    harness.run(model=None, resume=harness.folder)
    assert harness.asked == ["b"] and saved(harness, "score.json")["complete"]


@pytest.mark.parametrize("change", [dict(model="other.gguf"), "software"])
def test_a_run_cannot_be_finished_by_a_different_setup(harness, monkeypatch, change):
    harness.outcomes["b"] = ["failed", "ok"]
    with pytest.raises(SystemExit):
        harness.run()
    if change == "software":
        monkeypatch.setattr(bench_score.service, "runtime_provenance", lambda: {"runtimes": {"mlx": "2"}})
        change = {}
    with pytest.raises(SystemExit, match="Can't resume"):
        harness.run(resume=harness.folder, **change)


def test_a_refusal_is_asked_twice_before_it_counts(harness):
    harness.outcomes["a"] = ["refused", "ok"]
    harness.outcomes["b"] = ["refused"]
    harness.run()
    assert harness.asked == ["a", "a", "b", "b", "c"]
    result = saved(harness, "score.json")
    assert result["refused"] == 1 and result["score"] == pytest.approx(70)


def test_a_dead_server_stops_the_run(harness):
    harness.outcomes.update(a=["failed"], b=["failed"], c=["failed"])
    with pytest.raises(SystemExit):
        harness.run()
    assert "3 requests failed in a row" in saved(harness, "manifest.json")["sessions"][0]["failure"]


def test_a_quick_check_never_makes_a_score(harness, capsys):
    harness.run(quick=True)
    assert not (harness.folder / "score.json").exists() and saved(harness, "manifest.json")["quick"] is True
    assert "never scored" in capsys.readouterr().out


def test_a_small_context_is_turned_away(harness, monkeypatch):
    monkeypatch.setattr(bench_work, "route", lambda *a: bench_work.Route("llamacpp", "m", "m", 32768, 32768, 18088))
    with pytest.raises(SystemExit, match="The score needs 65,536"):
        harness.run()
    assert not harness.folder.exists()
