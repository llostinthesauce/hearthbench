"""Offline checks for challenge sampling and inert grading."""

import json
from pathlib import Path
import sys

import pytest

from evals.core import Response
from evals.datasets import challenge, fetch
from evals.offline import challenge_tools, tool_workflows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_work


def test_cache_required_before_starting(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    with pytest.raises(SystemExit, match="--fetch"):
        list(bench_work.challenge_tasks(0))
    (tmp_path / "challenge-v1-aime.json").write_text("{}")
    monkeypatch.setattr(fetch, "MANIFEST", tmp_path / "manifest.json")
    fetch.MANIFEST.write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        challenge.rows("aime")


def test_data_only_samples(monkeypatch):
    samples = {
        "aime": dict(question="sum?", answer="70"),
        "mmlu_pro": dict(question="pick", options=["a", "b"], answer="B"),
        "livecodebench_trace": dict(code="raise AssertionError", input="f()", output="[1, 2]"),
        "swe_patch": dict(patch="--- a/f\n+++ b/f\n-bad\n+good\n", problem_statement="fix",
                          instance_id="issue-12"),
    }
    monkeypatch.setattr(challenge, "rows", lambda k, _: [samples[k]]*15)
    first = list(bench_work.challenge_tasks(0))
    assert len({row[1] for row in first}) == len(first) == 6
    assert first == list(bench_work.challenge_tasks(0))
    assert first != list(bench_work.challenge_tasks(1))
    math, multiple, trace, repair = [t[-1] for t in first[:4]]
    assert math.grade("070")["answer"] and not math.grade("70 or 17")["answer"]
    assert multiple.grade("B")["answer"] and not multiple.grade("A")["answer"]
    assert trace.grade("[1,2]")["answer"] and not trace.grade("[true,2]")["answer"]
    assert not trace.grade("raise AssertionError")["answer"]
    assert "good" not in repair.prompt and repair.grade(" good")["answer"]
    with pytest.raises(ValueError, match="single-line"):
        challenge.question("swe_patch", 0, dict(samples["swe_patch"], patch="+x\n+y\n"))


def call(name, args):
    return Response("", finish_reason="tool_calls", tool_calls=[
        dict(name=name, arguments=args, raw_arguments=json.dumps(args), id="call1")
    ])


@pytest.mark.parametrize("case", list(challenge_tools.build_cases(42)))
def test_mock_tools_accept_only_expected_actions(case):
    class Client:
        def __init__(self, replies):
            self.replies = iter(replies)

        def complete(self, request):
            return next(self.replies)

    scenario = case.meta["scenario"]
    turns = [call(c.name, c.args) for stage in scenario.stages for c in stage.calls]
    final = Response(json.dumps(scenario.final), finish_reason="stop")
    ((score, _),) = tool_workflows.run_cases([case], Client(turns + [final]))
    assert score.passed
    for bad in [call("shell", {"cmd": "false"}), call(turns[0].tool_calls[0]["name"], {"extra": 1})]:
        ((score, _),) = tool_workflows.run_cases([case], Client([bad]))
        assert not score.passed and score.detail.startswith("wrong_")


def test_review_preserves_raw_results_and_rejects_ambiguous_wrappers():
    from work_report import challenge_review

    raw = dict(status="ok", strict=False, category="aime", answer="**70**",
               score=0, rubric={"answer": "70"})
    reviewed = challenge_review(raw)
    assert reviewed["score"] == 1 and not reviewed["format_ok"] and not reviewed["strict"]
    assert raw["score"] == 0
    for text in ("**71**", "Maybe **70**", "**70** or **71**", "70 then 70"):
        assert challenge_review(dict(raw, answer=text))["score"] == 0
    assert challenge_review(dict(raw, status="truncated"))["score"] == 0
    trace = dict(raw, category="livecodebench_trace", rubric={"answer": "[1, 2]"},
                 answer="```json\n[1,2]\n```")
    assert challenge_review(trace)["score"] == 1


def test_challenge_report_excludes_truncation_and_preserves_raw(tmp_path):
    from work_report import report

    model = "local-test"
    plan = dict(suite="challenge-v1", seed=0, repeats=1, tasks=2, case_ids=["a", "b"],
                runs=[dict(model=model, path="rows.jsonl", status="complete")])
    (tmp_path / "manifest.json").write_text(json.dumps(plan))
    row = dict(model=model, id="a", trial=0, seed=0, category="aime", strict=False,
               format_ok=None, status="ok", answer="**70**", rubric={"answer": "70"},
               score=0, seconds=2, generated=10)
    cut = dict(row, id="b", status="truncated", strict=None, score=None)
    raw = json.dumps(row) + "\n" + json.dumps(cut) + "\n"
    path = tmp_path / "rows.jsonl"
    path.write_text(raw)
    report(tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())["models"][model]
    assert (result["strict"], result["scored"], result["truncated"]) == (0, 1, 1)
    assert result["format_misses"] == 1 and result["macro"] == 1
    assert path.read_text() == raw
    assert "partial" in (tmp_path / "README.md").read_text()


def test_source_drift_fails_even_with_matching_local_manifest(tmp_path, monkeypatch):
    from hashlib import sha256

    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(fetch, "MANIFEST", tmp_path / "manifest.json")
    name = "challenge-v1-aime.json"
    payload = json.dumps({"rows": [dict(row_idx=i, row={"answer": "0"}) for i in range(15)]}).encode()
    (tmp_path / name).write_bytes(payload)
    url = ("https://datasets-server.huggingface.co/rows?dataset=opencompass/AIME2025"
           "&config=AIME2025-I&split=test&offset=0&length=15")
    fetch.MANIFEST.write_text(json.dumps({name: sha256(payload).hexdigest(), name+"::url": url}))
    with pytest.raises(ValueError, match="source changed"):
        challenge.rows("aime")
