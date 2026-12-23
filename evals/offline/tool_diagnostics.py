"""Native tool-call probes with response evidence for parser diagnosis."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ..core import Case, EvalClient, Response, Score
from . import toolcall

_TOOL_MARKUP = re.compile(r"<tool_call>|<function=|<\|tool_call(?:\|)?>|\[TOOL_CALLS\]", re.I)
_PAYLOAD_TOOL = toolcall._fn(
    "stage_manifest",
    "Stage an inert manifest for validation.",
    {
        "job": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "dry_run": {"type": "boolean"},
                "bins": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["name", "dry_run", "bins"],
            "additionalProperties": False,
        },
    },
    ["job"],
)


def json_object(text: str) -> dict[str, Any]:
    """Decode an object without silently accepting duplicate keys."""
    def object_from_pairs(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def reject_constant(value):
        raise ValueError(f"non-JSON number {value}")

    value = json.loads(text, object_pairs_hook=object_from_pairs, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def json_key(value: Any) -> str:
    """Compare types as well as values, so false, zero and '0' differ."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def response_problem(response: Response, *, expects_call: bool) -> str:
    if response.error:
        return "request_error"
    if response.finish_reason == "length":
        return "output_budget"
    if response.tool_envelope_error:
        return "invalid_tool_envelope"
    if response.arguments_unparseable:
        return "invalid_argument_json"

    ids = [call.get("id") for call in response.tool_calls]
    if any(not isinstance(identifier, str) or not identifier.strip() for identifier in ids):
        return "missing_call_id"
    if len(set(ids)) != len(ids):
        return "duplicate_call_id"

    for call in response.tool_calls:
        if not isinstance(call.get("name"), str) or not call["name"].strip():
            return "invalid_tool_envelope"
        if not isinstance(call.get("arguments"), dict):
            return "invalid_argument_json"
        try:
            json_object(call["raw_arguments"])
        except (KeyError, TypeError, ValueError):
            return "invalid_argument_json"
    if response.tool_calls:
        return "" if expects_call else "unexpected_tool_call"
    if _TOOL_MARKUP.search(response.text) or _TOOL_MARKUP.search(response.reasoning_content):
        return "unparsed_tool_markup"
    if response.finish_reason == "tool_calls":
        return "empty_tool_envelope"
    return "no_structured_call" if expects_call else ""


def build_cases(limit: int = 0, **_: object) -> list[Case]:
    # Keep the replay messages, schemas and sampling from the two historical
    # recovery cases so a technician can compare a parser-bypassed launch.
    replay_ids = {"tc_recover_bad_path", "tc_recover_empty_result"}
    replays = [
        replace(case, case_id=f"protocol_{case.case_id}", meta={**case.meta, "group": "recovery_replay"})
        for case in toolcall.build_cases() if case.case_id in replay_ids
    ]
    expected = {"job": {"name": 'Café "A" / rack\\west', "dry_run": True, "bins": [2, 7]}}
    prompt = 'Stage a dry run for the exact manifest name Café "A" / rack\\west, for bins 2 then 7.'
    cases = [
        Case(
            case_id=f"protocol_nested_{mode}",
            prompt=prompt,
            system="Return the requested native tool call with the exact data supplied.",
            tools=(_PAYLOAD_TOOL,),
            tool_choice=choice,
            meta={"group": mode, "arguments": expected},
        )
        for mode, choice in (
            ("auto", "auto"),
            ("required", "required"),
            ("named", {"type": "function", "function": {"name": "stage_manifest"}}),
        )
    ] + replays
    return cases[:limit] if limit else cases


def score_response(case: Case, response: Response) -> Score:
    problem = response_problem(response, expects_call=True)
    if problem:
        detail = response.tool_envelope_error or f"finish={response.finish_reason or 'unset'}"
        return Score.binary(False, f"{problem}: {detail}")
    if "arguments" not in case.meta:
        score = toolcall.score_response(case, response)
        return Score.binary(score.passed, f"{'pass' if score.passed else 'wrong_recovery_call'}: {score.detail}")
    if len(response.tool_calls) != 1:
        return Score.binary(False, "wrong_call_count: expected one call")
    call = response.tool_calls[0]
    if call["name"] != "stage_manifest":
        return Score.binary(False, "wrong_tool: expected stage_manifest")
    exact = json_key(call["arguments"]) == json_key(case.meta["arguments"])
    return Score.binary(exact, "pass: exact native call" if exact else "wrong_arguments: changed manifest data")


def trace_turn(case: Case, response: Response) -> dict[str, Any]:
    return {"request": asdict(case), "response": asdict(response)}


def write_trace(directory: Path | None, case: Case, turns: list[dict[str, Any]], score: Score) -> None:
    if directory is None:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case.case_id}.json"
    path.write_text(json.dumps({"turns": turns, "score": asdict(score)}, ensure_ascii=False, indent=2) + "\n")


def run_cases(cases: list[Case], client: EvalClient, *, transcript_dir: Path | None = None, **_: object):
    results = []
    for case in cases:
        response = client.complete(case)
        score = score_response(case, response)
        write_trace(transcript_dir, case, [trace_turn(case, response)], score)
        results.append((score, response))
    return results


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **toolcall.summarize(rows),
        "outcomes": dict(Counter(str(row["detail"]).partition(":")[0] for row in rows)),
    }
