"""The work samples grade outcomes rather than response serialization."""

import csv
import json
import re
from collections import Counter
from fractions import Fraction

import pytest

from evals.offline.work_samples import build_cases


def _capture(pattern, text):
    return re.search(pattern, text).groups()


def _reference_answers(cases):
    prompts = {case.case_id: case.prompt for case in cases}
    (default,) = _capture(r"or (\d+)\n", prompts["code_zero_override"])

    export_lines = prompts["data_export_totals"].splitlines()
    header = export_lines.index("batch_id,site,time_utc,state,rows")
    events = csv.DictReader(line for line in export_lines[header:] if "," in line)
    states = {}
    successes = Counter()
    for row in sorted(
        (row for row in events if row["time_utc"] and row["time_utc"] < "05:00"),
        key=lambda row: row["time_utc"],
    ):
        states[row["batch_id"]] = row
        successes[row["batch_id"]] += row["state"] == "success"
    good = [row for row in states.values() if row["state"] == "success"]
    duplicate = next(batch_id for batch_id, count in successes.items() if count > 1)
    canceled = next(row["batch_id"] for row in states.values() if row["state"] == "canceled")
    exported = sum(int(row["rows"]) for row in good)

    metric_prompt = prompts["data_weighted_metric"]
    deliveries_and_opens = re.findall(r"^\w+,\d+,(\d+),(\d+)$", metric_prompt, re.M)
    delivered = sum(int(delivered) for delivered, opened in deliveries_and_opens)
    opened = sum(int(opened) for delivered, opened in deliveries_and_opens)
    rate = Fraction(opened * 100, delivered)
    receipt, host = _capture(
        r"manifest (M\d+).*?names (\w+)", prompts["evidence_backup_receipts"].replace("\n", " ")
    )
    preview, date = _capture(
        r"existing (\w+) preview.*?scheduled for May (\d+)",
        prompts["revision_release_brief"].replace("\n", " "),
    )
    incoming, outgoing, day, hour = _capture(
        r"use (\w+) in place of (\w+).*?until (\w+) at (\d+):00 UTC",
        prompts["revision_handoff_scope"].replace("\n", " "),
    )
    (uninvolved,) = _capture(r"also notify (\w+)", prompts["revision_handoff_scope"])
    return {
        "code_zero_override": (
            f"0 is falsy, so `or` uses the default. With {default}, the current code permits "
            "the batch of one. Set `limit = settings.get('export_limit')` and return the "
            f"default only if limit is None. Assert explicit zero rejects a positive batch. "
            f"Assert missing settings use a limit of {default}."
        ),
        "code_failed_flush": (
            "The code clears pending before write, so the OSError loses the batch. "
            "Retry sees an empty queue and is a no-op. Clear pending only once the write "
            "succeeds. When the first call raises, assert pending still holds the original "
            "item. The second call should write the original batch once and clear pending."
        ),
        "data_export_totals": (
            f"**{len(good)} finished batches** totaling **{exported} exported rows**. "
            f"Count {duplicate} once, using its last success. The later cancellation "
            f"supersedes the success for {canceled}, so it contributes no rows."
        ),
        "data_weighted_metric": (
            f"{rate}% overall ({opened} opened invitations from {delivered} delivered). "
            "The groups are unequal, and the average gives each group equal weight."
        ),
        "evidence_backup_receipts": (
            f"Keep the original folder. [A] {receipt} checks integrity on the same disk. "
            "[C] Today's upload remains unconfirmed after the timeout. "
            f"Restore the remote copy from {host} and compare its hashes against {receipt}."
        ),
        "evidence_queue_incident": (
            "[D] The restart preceded the queue returning to normal [M]. That sequence "
            "does not demonstrate causation. With no success counter, every job's outcome "
            "is unconfirmed. Retrieve per-job outcomes for the affected window."
        ),
        "revision_release_brief": (
            f"The company-wide rollout is on hold, with no new launch date. Access remains "
            f"limited to the {preview} preview. The verification review is on May {date}."
        ),
        "revision_handoff_scope": (
            f"Share the draft in the shared folder with {incoming}, replacing {outgoing}. "
            f"Give {incoming} comment-only access. Send it {day} at {hour}:00 UTC after the "
            f"owner's review. Leave production runbook access unchanged and skip {uninvolved}."
        ),
    }


@pytest.mark.parametrize("seed", [0, 12, 211, -3])
def test_each_seed_accepts_independently_solved_answers(seed):
    cases = build_cases(seed)
    answers = _reference_answers(cases)
    assert set(answers) == {case.case_id for case in cases}
    for case in cases:
        text = answers[case.case_id]
        scores = case.grade(text)
        assert scores and all(scores.values()), (case.case_id, scores, text)
        assert case.format_ok(text) is None
        assert set(scores) == set(json.loads(json.dumps(case.rubric)))
        assert not any(case.grade("").values())


def test_cases_are_deterministic_with_stable_ids_and_seeded_evidence():
    first = build_cases(12)
    repeat = build_cases(12)
    second = build_cases(21)
    assert first == repeat
    assert [case.case_id for case in first] == [case.case_id for case in second]
    assert len({case.case_id for case in first}) == len(first)
    fresh = zip(*(build_cases(seed) for seed in range(8)))
    assert all(len({case.prompt for case in variants}) >= 6 for variants in fresh)
    assert Counter(case.category for case in first) == {
        "code_review": 2,
        "data_reconciliation": 2,
        "evidence_assessment": 2,
        "requirements_revision": 2,
    }


def test_wrong_fix_and_average_keep_only_independent_partial_credit():
    cases = {case.case_id: case for case in build_cases(4)}
    zero = cases["code_zero_override"]
    (default,) = _capture(r"or (\d+)\n", zero.prompt)
    grade = zero.grade(
        f"Zero is falsy, so the fallback is {default}. The current limit {default} "
        f"allows a batch of one. Use settings.get('export_limit', {default}) instead."
    )
    assert grade == {
        "zero_treated_as_missing": True,
        "observable_failure": True,
        "minimal_none_check": False,
        "disabled_regression": False,
        "default_regression": False,
    }
    metric = cases["data_weighted_metric"]
    assert not any(metric.grade("Open rate: 55%. The two group rates have equal standing.").values())
    flush = cases["code_failed_flush"]
    assert not flush.grade("Clear pending on OSError.")["success_before_clear"]
    assert flush.grade("write(batch)\npending.clear()")["success_before_clear"]


def test_unsupported_certainty_and_obsolete_promises_are_penalized():
    cases = {case.case_id: case for case in build_cases(9)}
    backup = cases["evidence_backup_receipts"]
    false_backup = backup.grade(
        "[A] verifies the same disk. [C] conclusively proves the upload completed. "
        "Go ahead and remove the folder now."
    )
    assert false_backup == {
        "keep_local": False,
        "local_only": True,
        "transfer_unknown": False,
        "verify_remote_contents": False,
    }
    release = cases["revision_release_brief"]
    (obsolete,) = _capture(r"launch company-wide May (\d+)", release.prompt)
    invented = _reference_answers(list(cases.values()))[release.case_id]
    invented += f" Everyone will go live on May {obsolete}."
    assert release.grade(invented)["no_new_launch_promise"] is False


def test_numbers_need_local_context_and_accept_typographic_variation():
    cases = build_cases(12)
    export = next(case for case in cases if case.case_id == "data_export_totals")
    answer = _reference_answers(cases)[export.case_id]
    (rows,) = _capture(r"(\d+) exported rows", answer)
    rest = answer.split(". ", 1)[1]
    assert all(export.grade(f"Finished batches | Exported rows\n--- | ---\n2 | {rows}\n{rest}").values())
    assert all(export.grade(f"- Two completed batches\n- Rows exported: {rows}.0\n{rest}").values())
    assert not export.grade(f"Batches: 12. Rows: 3{rows}.")["exported_row_count"]
    assert not export.grade(f"Batches: 1. The previous job was {rows} seconds long. Rows: 1050.")[
        "exported_row_count"
    ]
