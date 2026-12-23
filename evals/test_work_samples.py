"""The work samples grade outcomes rather than response serialization."""

import csv
import json
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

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


def _graded(case_id, text, seed=12):
    return next(case for case in build_cases(seed) if case.case_id == case_id).grade(text)


def _facts(seed=12):
    """The values a written answer needs, read from the prompts."""
    prompts = {case.case_id: case.prompt for case in build_cases(seed)}
    answer = _reference_answers(build_cases(seed))
    handoff = prompts["revision_handoff_scope"].replace("\n", " ")
    return dict(
        default=_capture(r"or (\d+)\n", prompts["code_zero_override"])[0],
        note=_capture(r"currently holds \w+ #(\d+)", prompts["code_failed_flush"])[0],
        rows=_capture(r"(\d+) exported rows", answer["data_export_totals"])[0],
        repeated=_capture(r"Count (B\d+) once", answer["data_export_totals"])[0],
        rate=_capture(r"(\d+)% overall", answer["data_weighted_metric"])[0],
        delivered=_capture(r"from (\d+) delivered", answer["data_weighted_metric"])[0],
        receipt=_capture(r"manifest (M\d+)", prompts["evidence_backup_receipts"])[0],
        host=_capture(r"started to (\w+)", prompts["evidence_backup_receipts"])[0],
        restart=_capture(r"was restarted at\s+(13:\d+)", prompts["evidence_queue_incident"])[0],
        normal=_capture(r"At (13:\d+)\s+depth returned", prompts["evidence_queue_incident"])[0],
        incoming=_capture(r"use (\w+) in place of", handoff)[0],
        day=_capture(r"until (\w+) at", handoff)[0],
        hour=_capture(r"at (\d+):00 UTC", handoff)[0],
    )


@pytest.mark.parametrize("case_id, check, right, wrong", [
    ("code_zero_override", "zero_treated_as_missing",
     "`or {default}` treats `0` as unset.",
     "If the setting is 0 it returns 0, otherwise the default. The current code is robust."),
    ("code_zero_override", "observable_failure",
     'should_export({{"export_limit": 0}}, 1)  # True, when it should be False',
     'should_export({{"export_limit": 0}}, 1)  # False, so the export is disabled'),
    ("code_zero_override", "disabled_regression",
     'settings = {{"export_limit": 0}}\nassert export_limit(settings) == 0\nassert not should_export(settings, 1)',
     'settings = {{"export_limit": 0}}\nassert export_limit(settings) == {default}\nassert should_export(settings, 1)'),
    ("code_zero_override", "default_regression",
     'for settings in ({{}}, {{"export_limit": None}}):\n    assert export_limit(settings) == DEFAULT_LIMIT',
     "def test_missing_limit_uses_plan_default():\n    pass"),
    ("code_failed_flush", "premature_clear",
     "The queue is drained before the write is attempted.",
     "Clear pending only after the write succeeds."),
    ("code_failed_flush", "retry_observes_empty_queue",
     "Any later `flush()` returns early because `pending` is empty.",
     "Any later `flush()` writes the note again."),
    ("code_failed_flush", "success_before_clear",
     "try:\n    write(batch)\nexcept OSError:\n    pending[:0] = batch\n    raise",
     "pending.clear()\ntry:\n    write(batch)\nexcept OSError:\n    log()\n    raise"),
    ("code_failed_flush", "first_failure_keeps_item",
     "with pytest.raises(OSError):\n    flush(write)\n\nassert pending == [{note}]",
     "with pytest.raises(OSError):\n    flush(write)\n\nassert pending == []"),
    ("code_failed_flush", "retry_writes_and_clears",
     "1. Call flush again with a working writer.\n2. Assert it saves #{note}.\n3. Assert `pending == []`.",
     "1. Call flush again with a working writer.\n2. Assert it saves #{note}.\n3. Assert no error is raised."),
    ("data_export_totals", "exported_row_count",
     "Total rows: 1 + 2 = {rows}\n\n| Batch | Rows |\n|---|---|\n| B1 | 7 |",
     "Total rows: 1 + 2 = 3{rows}\n\nThe draft said {rows} rows."),
    ("data_export_totals", "deduplicated_repeat",
     "- {repeated}: two successes.\n- The 04:15 event is authoritative, so it counts once.",
     "- {repeated}: two successes.\n- It counts twice, and the last one is at 04:15."),
    ("data_weighted_metric", "weighted_rate",
     "Overall: $\\boxed{{{rate}\\%}}$",
     "Overall: $1{rate}\\%$"),
    ("data_weighted_metric", "total_delivered",
     "Delivered: 100 (first) + 200 (second) = {delivered}",
     "Delivered: 100 (first) + 200 (second) = 300. The other column shows {delivered} delivered."),
    ("data_weighted_metric", "weighting_explained",
     "It averages the two rates, but the total has to weight by delivered volume.",
     "It averages the two rates, which gives a different answer."),
    ("evidence_backup_receipts", "keep_local",
     "Don't remove the folder. The log can't be read as \"safe to delete\".",
     "Don't remove the original disk. The folder itself is safe to delete."),
    ("evidence_backup_receipts", "transfer_unknown",
     "[C] The timeout and missing flag do not prove that the upload completed.",
     "[C] The timeout proves the upload failed. The mirror did not record a manifest."),
    ("evidence_backup_receipts", "local_only",
     "[A] is a check on the local side only.",
     "[A] proves the mirror is current."),
    ("evidence_backup_receipts", "verify_remote_contents",
     "Go to {host} directly.\nRead every file there.\nCheck the hashes against {receipt}.",
     "Go to {host} directly.\nCheck that the upload job wrote its status flag."),
    ("evidence_queue_incident", "observed_sequence",
     "Depth was back to normal at {normal} [M]. The service was restarted at {restart} [D].",
     "Depth was back to normal [M]. There was a restart at some point [D]."),
    ("evidence_queue_incident", "causality_unknown",
     "**Did the restart cause recovery?**\nNot established.",
     "The restart caused the recovery. It is not known which jobs finished."),
    ("evidence_queue_incident", "request_per_job_evidence",
     "**Next record to retrieve.** Per-job final states from the consumer.",
     "**Next record to retrieve.** The deploy record. The consumer sample has no job ID."),
    ("revision_release_brief", "rollout_on_hold",
     "Approval for the company-wide launch was withdrawn; nothing is scheduled.",
     "The company-wide launch goes ahead; nothing else is scheduled."),
    ("revision_handoff_scope", "comment_only_access",
     "| Item | Final |\n|---|---|\n| Reviewers | {incoming} |\n| Access | Comment only |",
     "| Item | Final |\n|---|---|\n| Reviewers | the group |\n| Access | Comment only |"),
    ("revision_handoff_scope", "current_time_and_gate",
     "- Timing: {day} at {hour}:00 UTC.\n- Only after the owner's review.",
     "- Review the draft.\n- Give the group access.\n- Timing: {day} at {hour}:00 UTC."),
])
def test_right_answers_pass_in_other_shapes_and_wrong_ones_still_fail(case_id, check, right, wrong):
    facts = _facts()
    assert _graded(case_id, right.format(**facts))[check], right.format(**facts)
    assert not _graded(case_id, wrong.format(**facts))[check], wrong.format(**facts)


def test_calling_the_broken_code_correct_earns_nothing_for_finding_the_bug():
    default = _facts()["default"]
    review = (f"If the limit is 0 it returns 0, and a missing key returns the default. A batch of 1 exports under "
              f"the {default} default.")
    found = ("zero_treated_as_missing", "observable_failure")
    assert not any(_graded("code_zero_override", review + " Stick to the current code.")[check] for check in found)
    # Saying what already works is not the same thing.
    fine = _graded("code_zero_override", f"0 is falsy, so it returns the default, {default}, and allows a batch of 1. "
                                         "The current code is correct for missing keys.")
    assert all(fine[check] for check in found)


def test_a_reply_stuck_repeating_itself_is_graded_quickly():
    # In its own process, so a slow pattern fails here instead of hanging the suite.
    code = ("from evals.offline.work_samples import build_cases\n"
            "for text in ('write(batch) ' + '# ' * 5000, 'write(batch) # a ' * 500, 'rows: ' + '1 + ' * 3000):\n"
            "    [case.grade(text) for case in build_cases(12)]\n")
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True, timeout=30)
