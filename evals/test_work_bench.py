"""Local work run integrity, score denominators and anonymous review."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_work
import work_report
import work_pi
from evals.core import Case, EvalClient, Response, Score
from evals.offline import tool_workflows
from scripts import bench_quality


def test_suite_distinguishes_trials_from_unique_cases():
    a, b = [list(bench_work.tasks(seed)) for seed in (79, 80)]
    assert len(a) == 15 == len({t[0] for t in a})
    assert len({t[1] for t in a}) == 6
    assert [t[0] for t in a] == [t[0] for t in b]
    assert [t[2] for t in a] != [t[2] for t in b]


def test_server_sampler_and_effort_on_wire():
    bodies = []

    class Result:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}'

    def send(req, **_):
        bodies.append(json.loads(req.data))
        return Result()

    for name in ("qwen4-35b-oq6e", "gemma"):
        EvalClient(model=name, opener=send, server_sampling=True, enable_thinking=None).complete(
            Case("test", "Reply OK", max_tokens=65536)
        )
    assert all("temperature" not in b and "top_p" not in b and b["max_tokens"] == 65536 for b in bodies)
    assert bodies[0]["reasoning_effort"] == "xhigh" and bodies[0]["enable_thinking"]
    assert "reasoning_effort" not in bodies[1] and "enable_thinking" not in bodies[1]


def test_workflow_format_is_distinct_from_actions_and_fields():
    case = tool_workflows.build_cases(limit=1)[0]
    text = json.dumps(case.meta["scenario"].final)
    response = Response("Report\n" + text + "\nEnd.", finish_reason="stop")
    checks, valid = bench_work.workflow_grade(case, Score.binary(False, "final_format: extra"), response)
    assert all(checks.values()) and valid is False
    checks, valid = bench_work.workflow_grade(case, Score.binary(False, "wrong_tool: denied"), response)
    assert not any(checks.values()) and valid is None
    ambiguous = replace(response, text=text + "\n" + text)
    checks, _ = bench_work.workflow_grade(case, Score.binary(False, "final_format: extra"), ambiguous)
    assert sum(checks.values()) == 1


def test_listener_drift_stops_before_inference(monkeypatch):
    r = bench_work.Route("llamacpp", "example.gguf", "example.gguf", 4096, 2048, 18088)
    client = bench_work.VerifiedClient(r, 2468, "", 10)
    monkeypatch.setattr(bench_work.serving_lifecycle, "port_pids", lambda port: (2345,))
    with pytest.raises(RuntimeError, match="listener changed"):
        client.complete(Case("id", "test"))


def test_pi_projects_need_real_file_reads_and_correct_totals():
    audit = work_pi.projects(42)[0]
    assert '"output_tokens": answer_tokens' in audit["files"]["bench_profile_api.py"]
    task = work_pi.projects(42)[1]
    key = task["rubric"]
    answer = f"{key['units']} billable units, ${key['amount']} net. A2 counts once."
    assert all(work_pi.grade(task, answer, set(task["files"])).values())
    assert not work_pi.grade(task, answer, set())["inspected_files"]
    assert not work_pi.grade(task, "No data", set(task["files"]))["amount"]
    with pytest.raises(ValueError, match="local endpoint"):
        work_pi.run(task, url="https://example.com", provider="omlx", model={}, key="", timeout=1)


def row(name="left", score=1.0):
    return dict(
        id="task1",
        category="example",
        trial=0,
        seed=1,
        model=name,
        score=score,
        strict=score == 1,
        format_ok=None,
        status="ok",
        seconds=1,
        generated=10,
        prompt="Is 2+2 four?",
        answer="yes" if score else "no",
        rubric={"test": "four"},
        checks={"test": bool(score)},
    )


def test_pairing_and_partial_coverage():
    left = row()
    right = row("right", 0.0)
    partial = dict(right, id="other", status="truncated", score=None)
    assert work_report.summarize([right, partial])["scored"] == 1
    matching = work_report.paired([[left], [right, partial]])
    assert work_report.delta(matching, 1, 10)["difference"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        work_report.paired([[left, left], [right]])
    with pytest.raises(ValueError, match="fixtures differ"):
        work_report.paired([[left], [dict(right, seed=89)]])
    with pytest.raises(ValueError, match="fixtures differ"):
        work_report.paired([[left], [dict(right, fixture_sha256="changed")]])


def test_review_is_separate_complete_and_bound_to_the_original_answer(tmp_path):
    sample = dict(row(score=0.0), checks={"test": False, "inspected_files": False})
    card = work_report.review_card(sample)
    assert "model" not in card and card["checks"] == {"test": None}
    assert work_report.review_card(dict(sample, category="tool_workflows")) is None
    assert work_report.review_card(dict(sample, status="truncated")) is None
    file = tmp_path / "assessment.json"

    def apply(cards):
        file.write_text(json.dumps({"reviewer": "test", "cards": cards}))
        work_report.adjudicate(tmp_path, [[sample]], file)

    with pytest.raises(ValueError, match="Missing"):
        apply([])
    with pytest.raises(ValueError, match="boolean"):
        apply([card])
    card.update(checks={"test": True}, note="Valid alternative wording")
    with pytest.raises(ValueError, match="mismatched"):
        apply([dict(card, answer="changed")])
    with pytest.raises(ValueError, match="Duplicate"):
        apply([card, card])
    apply([card])
    result = json.loads((tmp_path / "reviewed.json").read_text())
    assert result["models"]["left"]["macro"] == 0.5
    assert sample["score"] == 0.0 and not sample["checks"]["test"]


def test_anonymous_cards_never_expose_identity_or_execute_answers(tmp_path):
    names = ["private-name-1", "private-name-2"]
    pairs = [(dict(row(names[0]), answer="</script><script>throw 42</script>"), row(names[1], 0))]
    work_report.blind_bundle(tmp_path, names, pairs, 17)
    html = (tmp_path / "review.html").read_text()
    assert not any(n in html for n in names) and "</script><script>throw" not in html
    key = json.loads((tmp_path / "answer-key.json").read_text())
    a, b = key["records"]
    assert a["model_by_candidate"]["A"] == b["model_by_candidate"]["B"]
    file = tmp_path / "ratings.json"
    file.write_text(json.dumps({"bundle": "bad", "votes": ["A", "B"]}))
    with pytest.raises(ValueError, match="match"):
        work_report.tally(tmp_path, file)
    file.write_text(json.dumps({"bundle": key["bundle"], "votes": ["A", "B"]}))
    work_report.tally(tmp_path, file)
    results = json.loads((tmp_path / "preferences.json").read_text())
    assert results["votes"] == 2 and results["disagreements"] == 0


def test_legacy_scorecard_excludes_partial_and_missing_answers():
    for text, status in [("", "truncated_before_answer"), ("4", "truncated_partial_answer")]:
        response = Response(text, finish_reason="length")
        result = bench_quality._case_row(Case("id", ""), Score.binary(False), response, "test", "score", {})
        assert result["status"] == status and result["stop_reason"] == "length"


def test_work_nemochonk_uses_catalog_and_max(monkeypatch):
    entry = dict(model="nemochonk", artifact=bench_work.daily_model.CATALOG["nemochonk"].artifact,
                 context_tokens=65536, max_tokens=16384)
    monkeypatch.setattr(bench_work.daily_model, "catalog_entry", lambda config, key: entry)
    route = bench_work.route({}, "nemochonk")
    assert route.backend == "omlx" and route.output == 16384 and route.context == 65536
    client = bench_work.VerifiedClient(route, 1234, "fake", 10)
    assert client.reasoning_effort == work_pi.effort(route.model) == "max"
    assert work_pi.effort("qwen4-35b-oq6e") == "xhigh"
    monkeypatch.setattr(bench_work.daily_model, "catalog_entry", lambda config, key: None)
    with pytest.raises(ValueError, match="Missing oMLX profile"):
        bench_work.route({}, "nemochonk")
