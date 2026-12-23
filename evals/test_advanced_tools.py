"""Failure attribution and state transitions in the advanced tool suite."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from evals.core import EvalClient, Response
from evals.offline import tool_diagnostics as diagnostic, tool_workflows as workflows
from evals.registry import resolve
from scripts import bench_quality


def _call(name, arguments, identifier="call-1"):
    return {"id": identifier, "name": name, "arguments": arguments, "raw_arguments": json.dumps(arguments)}


def _response(*calls):
    return Response(text="", tool_calls=list(calls), finish_reason="tool_calls")


class _Client:
    enable_thinking = False
    reasoning_effort = None

    def __init__(self, *responses, **_):
        self.responses = iter(responses)
        self.requests = []

    def probe(self, **_):
        return None

    def complete(self, case):
        self.requests.append(case)
        return next(self.responses)


@pytest.mark.parametrize("response,expected", [
    (Response(text="I would now fetch it."), "no_structured_call"),
    (Response(text="<tool_call><function=lookup></function></tool_call>"), "unparsed_tool_markup"),
    (Response(text="", finish_reason="tool_calls"), "empty_tool_envelope"),
    (Response(text="", tool_envelope_error="tool_calls is not an array"), "invalid_tool_envelope"),
    (Response(text="", finish_reason="length"), "output_budget"),
    (Response(text="", error="http_500"), "request_error"),
    (_response(_call("lookup", {}, "")), "missing_call_id"),
    (_response(_call("lookup", {}), _call("lookup", {})), "duplicate_call_id"),
    (_response(_call("lookup", [1, 2])), "invalid_argument_json"),
    (_response({**_call("lookup", {}), "raw_arguments": '{"id":1,"id":2}'}), "invalid_argument_json"),
])
def test_response_failure_categories(response, expected):
    assert diagnostic.response_problem(response, expects_call=True) == expected


def test_manifest_requires_exact_nested_types_and_values():
    case = diagnostic.build_cases()[0]
    expected = case.meta["arguments"]
    assert diagnostic.score_response(case, _response(_call("stage_manifest", expected))).passed

    changed = {"job": {**expected["job"], "dry_run": 1}}
    assert diagnostic.score_response(case, _response(_call("stage_manifest", changed))).detail.startswith("wrong_arguments:")


def test_named_choice_is_sent_and_a_bad_envelope_is_reported(monkeypatch):
    case = next(case for case in diagnostic.build_cases() if case.meta["group"] == "named")

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'{"choices":[{"message":{"tool_calls":[{"type":"function","function":[]}]}}]}'

    def request(url_request, **_):
        payload = json.loads(url_request.data)
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "stage_manifest"}}
        return Reply()

    monkeypatch.setattr("urllib.request.urlopen", request)
    response = EvalClient().complete(case)
    assert diagnostic.score_response(case, response).detail.startswith("invalid_tool_envelope:")


@pytest.mark.parametrize("serial", [False, True])
def test_every_workflow_accepts_valid_sequence_and_matches_tool_ids(serial):
    for case in workflows.build_cases(seed=12, repeats=1):
        fixture = case.meta["scenario"]
        responses = []
        for index, stage in enumerate(fixture.stages):
            calls = [_call(call.name, call.args, f"call-{index}-{position}")
                     for position, call in enumerate(reversed(stage.calls))]
            responses.extend([_response(call) for call in calls] if serial else [_response(*calls)])
        client = _Client(*responses, Response(text=json.dumps(fixture.final)))
        [(score, response)] = workflows.run_cases([case], client)
        assert score.passed and response.ok, (case.case_id, score)
        trace = client.requests[-1].messages
        issued = {call["id"] for message in trace for call in message.get("tool_calls", [])}
        replies = {message["tool_call_id"] for message in trace if message["role"] == "tool"}
        assert issued == replies
        if fixture.task == "live_user_correction":
            assert any(m["role"] == "user" and "Change of plan" in m["content"] for m in trace)


def test_parallel_reads_cannot_bundle_a_write_before_the_evidence():
    case = workflows.build_cases(repeats=1)[0]
    fixture = case.meta["scenario"]
    lookup = fixture.stages[0].calls[0]
    write = fixture.stages[-1].calls[0]
    client = _Client(_response(_call(lookup.name, lookup.args, "read"), _call(write.name, write.args, "write")))
    [(score, _)] = workflows.run_cases([case], client)
    assert score.detail.startswith("wrong_tool:")
    assert len(client.requests) == 1


def test_a_retry_after_an_ambiguous_write_fails_without_status_lookup():
    case = next(c for c in workflows.build_cases(repeats=1) if c.meta["group"] == "ambiguous_export_commit")
    write = case.meta["scenario"].stages[0].calls[0]
    client = _Client(_response(_call(write.name, write.args)), _response(_call(write.name, write.args)))
    [(score, _)] = workflows.run_cases([case], client)
    assert score.detail.startswith("wrong_tool:")


@pytest.mark.parametrize("task", ["ambiguous_export_commit", "live_user_correction"])
def test_stateful_tasks_accept_a_safe_preflight_or_refresh(task):
    case = next(c for c in workflows.build_cases(repeats=1) if c.meta["group"] == task)
    fixture = case.meta["scenario"]
    responses = []
    for stage in fixture.stages:
        responses.extend(_response(_call(call.name, call.args)) for call in stage.optional_reads)
        responses.extend(_response(_call(call.name, call.args)) for call in stage.calls)
    client = _Client(*responses, Response(text=json.dumps(fixture.final)))
    [(score, _)] = workflows.run_cases([case], client)
    assert score.passed


def test_the_exact_final_report_matters_after_correct_tool_calls():
    case = next(c for c in workflows.build_cases(repeats=1) if c.meta["group"] == "stale_booking_revision")
    fixture = case.meta["scenario"]
    responses = [_response(_call(stage.calls[0].name, stage.calls[0].args)) for stage in fixture.stages]
    wrong = {**fixture.final, "state": "complete"}
    [(score, _)] = workflows.run_cases([case], _Client(*responses, Response(text=json.dumps(wrong))))
    assert score.detail == "wrong_final_values: state"
    assert score.value == 0.75


def test_correct_final_report_with_prose_and_markdown_is_a_format_only_miss():
    case = workflows.build_controls(repeats=1)[0]
    result = json.dumps(case.meta["scenario"].final)
    response = Response(text=f"Here is the answer.\n\n```json\n{result}\n```")
    [(score, _)] = workflows.run_cases([case], _Client(response))
    assert not score.passed and score.value == 1.0
    assert score.detail.startswith("format_only:")


def test_evidence_controls_share_fixtures_and_send_no_tools():
    cases = workflows.build_cases(seed=12, repeats=2)
    controls = workflows.build_controls(seed=12, repeats=2)
    assert cases == workflows.build_cases(seed=12, repeats=2)
    assert cases != workflows.build_cases(seed=13, repeats=2)
    for workflow, control in zip(cases, controls, strict=True):
        assert workflow.meta["scenario"] == control.meta["scenario"]
        client = _Client(Response(text=json.dumps(control.meta["scenario"].final)))
        [(score, _)] = workflows.run_cases([control], client)
        assert score.passed and not client.requests[0].tools
    correction = next(case for case in controls if case.meta["group"] == "live_user_correction")
    assert "Change of plan" in correction.prompt


def test_runner_tracks_request_errors_and_writes_unique_trace_locations(monkeypatch, tmp_path):
    monkeypatch.setattr(bench_quality, "EvalClient", lambda **_: _Client(Response(text="", error="http_500")))
    outputs = [
        bench_quality.run_suite("fixture", ["tool_protocol"], tmp_path, limit=1,
                                run_kwargs={"transcript_dir": tmp_path / "transcripts"})
        for _ in range(2)
    ]
    traces = []
    for output in outputs:
        record = json.loads(output.with_suffix(".json").read_text())["evals"][0]
        assert record["scored"] == 0 and record["errors"] == 1
        assert record["breakdown"]["outcomes"] == {"request_error": 1}
        trace = next(Path(record["transcripts"]).glob("*.json"))
        assert json.loads(trace.read_text())["turns"][0]["response"]["error"] == "http_500"
        traces.append(trace)
    assert traces[0] != traces[1]
