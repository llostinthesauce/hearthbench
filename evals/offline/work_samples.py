"""Seeded, self-contained work samples scored on observable answer claims.

The grader checks a bounded set of claims in prose. It does not execute an
answer, use its formatting as a proxy for correctness, or judge writing style.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from textwrap import dedent


Predicate = Callable[[str], bool]
Rule = tuple[str, str, Predicate]


@dataclass(frozen=True)
class WorkSample:
    case_id: str
    category: str
    prompt: str
    _rules: tuple[Rule, ...] = field(repr=False, compare=False)

    @property
    def rubric(self) -> dict[str, str]:
        return {name: criterion for name, criterion, _ in self._rules}

    def grade(self, text: str) -> dict[str, bool]:
        normalized = _expand_markdown_tables(_plain(text))
        return {name: predicate(normalized) for name, _, predicate in self._rules}

    def format_ok(self, text: str) -> None:
        return None


# Separates an answer from the label/value pairs added for its tables.
_PAIRS = "\f"


def _plain(text: str) -> str:
    """Lowercase, without Markdown emphasis or LaTeX markup."""
    text = text.casefold().translate(
        str.maketrans({"’": "'", "–": "-", "—": "-", "→": "->", "≤": "<=", "*": "", "`": "", "$": "", _PAIRS: " "})
    )
    text = re.sub(r"\\(?:right|long)?arrow\b|\\to\b", "->", text)
    text = re.sub(r"\\([%_#&()\[\]])", r"\1", text)
    text = re.sub(r"\\(?:text|textbf|mathrm|mathbf|boxed)\{([^{}]*)\}", r"\1", text)
    # A question and the answer under it are one statement.
    return re.sub(r"\?\s*\n\s*", "? ", text)


def _expand_markdown_tables(text: str) -> str:
    """Add local label/value pairs for Markdown tables with a separator row."""
    lines = text.splitlines()
    pairs = []
    for index, line in enumerate(lines[1:-1], start=1):
        separator = line.strip().strip("|").split("|")
        if len(separator) < 2 or not all(re.fullmatch(r":?-{2,}:?", cell.strip()) for cell in separator):
            continue
        labels = [cell.strip() for cell in lines[index - 1].strip().strip("|").split("|")]
        if len(labels) != len(separator):
            continue
        for row in lines[index + 1 :]:
            if "|" not in row:
                break
            values = [cell.strip() for cell in row.strip().strip("|").split("|")]
            if len(values) == len(labels):
                pairs.extend(f"{label}: {value}" for label, value in zip(labels, values))
    return text + _PAIRS + "\n".join(pairs)


def _has(*patterns: str) -> Predicate:
    compiled = tuple(re.compile(pattern) for pattern in patterns)
    return lambda text: all(pattern.search(text) for pattern in compiled)


def _clauses(text: str) -> list[str]:
    # A dot inside code or a number, and the ! in !=, don't end a clause. A list number isn't one.
    return [part for part in re.split(rf"[;\n{_PAIRS}]|!(?!=)|\.(?!\w)", text) if re.search(r"[^\W\d]", part)]


def _together(*patterns: str) -> Predicate:
    """All in one clause, which keeps claims local without requiring a sentence or list shape."""
    matches = _has(*patterns)
    return lambda text: any(matches(clause) for clause in _clauses(text))


def _following(span: int, topic: str, *patterns: str) -> Predicate:
    """A clause on the topic, with the rest in it or the next few. Lists, tables and tests spread out this way."""
    about, matches = _has(topic), _has(*patterns)

    def check(text: str) -> bool:
        clauses = _clauses(text.split(_PAIRS)[0])
        return any(about(clause) and matches("\n".join(clauses[i : i + span])) for i, clause in enumerate(clauses))

    return check


_HEDGE = re.compile(
    r"\b(?:not|never|no|nor|neither|either|cannot|whether|if|unless|until|once|only|before|after|when|did|does)\b"
    r"|n't\b|[\"“]"
)


def _claims(pattern: str) -> Predicate:
    """Stated outright, rather than denied, asked, quoted or made conditional earlier in the clause."""
    compiled = re.compile(pattern)
    return lambda text: any(
        not _HEDGE.search(clause[: match.start()]) for clause in _clauses(text) for match in compiled.finditer(clause)
    )


def _without(expected: Predicate, contradiction: Predicate) -> Predicate:
    return lambda text: expected(text) and not contradiction(text)


def _either(first: Predicate, second: Predicate) -> Predicate:
    return lambda text: first(text) or second(text)


def _both(first: Predicate, second: Predicate) -> Predicate:
    return lambda text: first(text) and second(text)


def _number(value: int) -> str:
    plain = str(value)
    grouped = f"{value:,}".replace(",", r"[,\u00a0 ]")
    digits = plain if plain == grouped else rf"(?:{plain}|{grouped})"
    return rf"(?<![\w.,-]){digits}(?:\.0+)?(?![.,]\d|\w)"


def _amount(label: str, value: int) -> Predicate:
    number = _number(value)
    # Exclude ranges and numeric estimates competing for the same label. A sum that reaches
    # the right total, a share such as 0.32 and a table's own rows aren't competing totals.
    part = r"\d[\d,]*(?:\s*\([^()\n]*\))?"
    working = rf"{part}(?:\s*\+\s*{part})+\s*(?:=|->)\s*{number}"
    correct = (
        rf"(?:{label})[^\d\n;.!?]{{0,48}}(?:{number}|{working})|{number}[^\d\n;.!?]{{0,28}}(?:{label})"
    )
    conflicting = _has(rf"(?:{label})\s*[:=]\s*(?!{number}|{working}|0\.\d)\d[\d,.]*")
    return _without(_has(correct), lambda text: conflicting(text.split(_PAIRS)[0]))


def _sample(case_id: str, category: str, prompt: str, *rules: Rule) -> WorkSample:
    return WorkSample(case_id, category, dedent(prompt).strip(), rules)


# A review that calls the broken code fine hasn't found the bug, whatever else it mentions.
_ACCEPTS_THE_CODE = _has(
    r"\b(?:current|existing) (?:code|implementation) (?:is|seems|appears|looks) (?:\w+ )?(?:sound|robust|correct|fine)\b"
    r"(?! (?:for|when|only|except|if|but)\b)|\bno fix is (?:needed|required)\b|\bstick (?:to|with) the current code\b"
)


def _zero_override(rng: random.Random) -> WorkSample:
    default = rng.choice((15, 25, 40, 60))
    workspace = rng.choice(("atlas", "cedar", "delta", "indigo", "marlow"))
    return _sample(
        "code_zero_override",
        "code_review",
        f"""
        Review this Python change for the next release. A missing export limit
        (None or no key) should use the plan default. An explicit 0 disables
        exports. A positive integer is a workspace override. Settings have
        already been validated.

            def export_limit(settings):
                return settings.get("export_limit") or {default}

            def should_export(settings, batch_size):
                limit = export_limit(settings)
                return limit != 0 and batch_size <= limit

        The {workspace} workspace saves export_limit=0 and has a batch of 1.
        The adjacent batch_size boundary is intentional. Write a short review
        covering what happens now, the smallest fix, and regression tests for
        both a disabled workspace and a workspace with no explicit limit.
        """,
        (
            "zero_treated_as_missing",
            "Explain that zero is falsy and the fallback expression consumes it.",
            _without(
                _either(
                    _together(
                        r"\b(?:0|zero)\b",
                        r"fals[ey]|truth(?:iness|y)|\bor\b",
                        r"default|fallback|missing|absent|unset|\breturn",
                    ),
                    _has(rf"\b0 or {default}\b"),
                ),
                _ACCEPTS_THE_CODE,
            ),
        ),
        (
            "observable_failure",
            f"Say that a batch of 1 is allowed after the configured 0 becomes {default}.",
            _without(
                _either(
                    _together(
                        _number(default),
                        r"(?:allows?|permits?|runs?|exports?|returns?\s+true|accepted|enabled|succeeds?)\b",
                        r"\b(?:1|one|batch(?:es)?)\b",
                    ),
                    _has(
                        r"should_export\((?:settings|\{\s*[\"']export_limit[\"']:\s*0\s*\}),\s*(?:batch_size\s*=\s*)?1\)"
                        r"[^\n]{0,40}\btrue\b"
                        rf"|\b1 <= {default}\b[^\n]{{0,30}}\btrue\b"
                    ),
                ),
                _ACCEPTS_THE_CODE,
            ),
        ),
        (
            "minimal_none_check",
            "Check identity with None before applying the default, preserving zero.",
            _without(
                _has(
                    r"\bis\s+(?:not\s+)?none\b"
                    r"|\bonly\s+(?:when|if)\b[^.!?\n]{0,70}\bnone\b"
                    r"|\bexplicit(?:ly)?\s+(?:check|test)[^.!?\n]{0,35}\bnone\b"
                ),
                _has(
                    r"(?:use|replace[^.\n]{0,30}with)\s+[^.\n]{0,55}\.get\([^\n)]*,\s*\d+\)\s*(?:instead|\.|$)"
                ),
            ),
        ),
        (
            "disabled_regression",
            "Test explicit zero and assert that a positive batch is rejected.",
            _following(
                3,
                r"\b(?:0|zero|disabled)\b",
                r"reject|returns?\s+false|\bfalse\b|no export|block|disallow|assert not should_export|assertfalse"
                r"|(?:doesn't|does not|must not|should not)\s+export",
            ),
        ),
        (
            "default_regression",
            f"Test an absent or None setting and verify the {default} default.",
            _following(
                2,
                r"\b(?:absent|missing|unset|omitted|no key|none|empty settings)\b|\{\s*\}",
                rf"{_number(default)}|==\s*\w*default\w*",
                r"\b(?:assert|limit|uses?|returns?|gets?|expect|default|falls? back)",
            ),
        ),
    )


def _failed_flush(rng: random.Random) -> WorkSample:
    item = rng.choice(("draft", "entry", "note", "revision", "record"))
    sequence = rng.randrange(31, 90)
    return _sample(
        "code_failed_flush",
        "code_review",
        f"""
        Review a synchronous save helper used by a local notes editor. write()
        either durably saves the whole batch or raises OSError before saving
        anything. The callback never changes pending. There is no concurrency.

            pending = []

            def flush(write):
                if not pending:
                    return
                batch = pending.copy()
                pending.clear()
                write(batch)

        pending currently holds {item} #{sequence}. The drive is briefly full.
        Describe the resulting state and the smallest repair. State what a
        regression test should verify when the first write fails and the
        next call succeeds.
        """,
        (
            "premature_clear",
            "Relate the clear-before-write order to losing the pending item on failure.",
            _either(
                _together(
                    r"\bclear\w*\b|empt(?:y|ies|ied)|\b(?:drain|remov|dequeu|consum)\w*",
                    r"before|first|already|prior to",
                    r"writ|save|oserror|fail|operation",
                ),
                _has(
                    r"\bfail\w*[^.\n]{0,20}\bafter\b[^\n]{0,20}\bclear"
                    # The same order given as steps.
                    r"|\bpending\.clear\(\)[^\n]*\n[^\n]*\bwrite\(batch\)[^\n]*\b(?:rais|fail)"
                ),
            ),
        ),
        (
            "retry_observes_empty_queue",
            "Explain that retry cannot persist the original item because the queue is now empty.",
            _together(
                r"\bretr(?:y|ies)|(?:next|second|later|subsequent) (?:call|flush)",
                r"empty|nothing|lost|loses|no[- ]?op|skip|returns? early"
                r"|(?:will not|won't|cannot|can't) (?:write|save|persist|retry)",
            ),
        ),
        (
            "success_before_clear",
            "Keep the batch queued until write succeeds, or restore it on failure before propagating the error.",
            _either(
                _has(
                    r"\b(?:clear\w*|keep\w*|retain\w*)\b[^.!?\n]{0,45}"
                    r"\b(?:after|until|only once|only if|when|once)\b[^.!?\n]{0,35}\b(?:success\w*|writ\w*|returns?)\b"
                    r"|\b(?:write|save)\b[^.!?\n]{0,25}\b(?:first|then|before)\b[^.!?\n]{0,30}\bclear\w*\b"
                    # Whole comment lines may come between. Each can match only one way, so a long run of # stays quick.
                    r"|\bwrite\(batch\)\s+(?:#[^\n]*\n\s*)*(?:#[^\n]*\s)?(?:\+\s*)?pending\.clear\(\)"
                ),
                _has(
                    r"\b(?:restor\w*|requeue\w*|keep\w*|retain\w*)\b[^.!?\n]{0,45}"
                    r"\b(?:on|for|when|if|after)\b[^.!?\n]{0,35}\b(?:fail\w*|oserror|error)\b"
                    r"|\bexcept\b[^\n]*:\s+pending(?:\[[^\]\n]*\]\s*=|\.(?:extend|insert)\()\s*[^\n]*\bbatch\b"
                ),
            ),
        ),
        (
            "first_failure_keeps_item",
            "Test that the first simulated failure leaves the original item pending.",
            _following(
                3,
                r"\b(?:first|fail|raise|oserror)",
                r"\b(?:remains?|keeps?|retains?|still|unchanged|preserve[sd]?|intact|survives?)\b"
                r"|\bassert pending == \[(?!\s*\])",
                r"\b(?:pending|queue|item|batch)\b",
            ),
        ),
        (
            "retry_writes_and_clears",
            "Test that the next call writes the original batch once and drains pending.",
            _following(
                5,
                r"\b(?:retry|next|second|subsequent|again)\b",
                r"writ|sav|persist",
                rf"\b(?:original|same|item|batch|once)\b|\b{sequence}\b",
                r"\b(?:pending|queue)\b[^.\n]{0,40}(?:clear|empty|drain)|(?:clear|empt|drain)\w*[^.\n]{0,20}\b(?:pending|queue)\b"
                r"|\bpending\b[^.\n]{0,24}\[\s*\]",
            ),
        ),
    )


def _export_totals(rng: random.Random) -> WorkSample:
    first = rng.randrange(18, 44)
    second = rng.randrange(45, 73)
    rejected = rng.randrange(90, 140)
    replacement = rng.randrange(150, 190)
    run = rng.randrange(180, 500)
    rows = [
        f"B{run},west,04:14,success,{first}",
        f"B{run},west,04:15,success,{first}",
        f"B{run + 1},east,04:47,error,{second + 8}",
        f"B{run + 1},east,04:51,success,{second}",
        f"B{run + 2},west,04:55,error,{rejected}",
        f"B{run + 3},east,05:00,success,{rejected + 1}",
        f"B{run + 4},west,04:19,success,{replacement}",
        f"B{run + 4},west,04:21,canceled,0",
    ]
    rng.shuffle(rows)
    table = "\n        ".join(rows)
    return _sample(
        "data_export_totals",
        "data_reconciliation",
        f"""
        Operations needs the count of finished batches and exported rows for
        04:00-05:00 UTC, excluding 05:00. For each batch ID, only its last
        event in the window is authoritative. Count a batch and its rows only
        if that event says success. The events are out of order.

        batch_id,site,time_utc,state,rows
        {table}

        Give the number of finished batches and exported rows, and explain why
        the repeated west success and the west cancellation count as they do.
        """,
        (
            "finished_batch_count",
            "Compute exactly 2 eligible batches.",
            _either(
                _amount(r"\b(?:finished |completed |successful )?batches\b", 2),
                _has(
                    r"\btwo\s+(?:finished\s+|completed\s+|successful\s+)?batches\b|\bbatches\s*[:=]\s*two\b"
                ),
            ),
        ),
        (
            "exported_row_count",
            f"Compute {first + second} exported rows.",
            _amount(r"\b(?:exported |total )?rows\b", first + second),
        ),
        (
            "deduplicated_repeat",
            f"Count the duplicate success of B{run} once.",
            _without(
                _following(
                    3,
                    rf"\bb{run}\b|repeat|duplicat",
                    r"\bonce\b|dedup|only one|latest|last|final|counted one time|single",
                ),
                _claims(rf"\bcount(?:s|ed)?\s+(?:both|twice)\b|\bboth\s+(?:\w+\s+)?count|\b{2 * first} rows\b"),
            ),
        ),
        (
            "canceled_batch_excluded",
            f"Omit B{run + 4} because its last event in the window was canceled.",
            _following(
                3,
                rf"\bb{run + 4}\b|cancel",
                r"cancel",
                r"\b(?:drop\w*|omit\w*|exclud\w*|supersed\w*|replac\w*|override\w*)\b"
                r"|no rows|zero rows|(?:not|doesn't)\s+count",
            ),
        ),
    )


def _weighted_metric(rng: random.Random) -> WorkSample:
    groups = rng.sample(("harbor", "north", "ridge", "south", "spring", "west"), 2)
    first = rng.choice((120, 140, 160))
    total = rng.choice((500, 600, 700))
    small_rate = rng.choice((80, 90))
    overall_rate = rng.randrange(32, 45)
    small_opened = first * small_rate // 100
    opened = total * overall_rate // 100
    second = total - first
    large_opened = opened - small_opened
    return _sample(
        "data_weighted_metric",
        "data_reconciliation",
        f"""
        What's the open rate for delivered invitations across these two mail
        groups? Each invitation appears in exactly one group. Opened counts
        include unique opens for delivered invitations only. A draft dashboard
        just takes the average of the two group rates.

        group,sent,delivered,opened
        {groups[0]},{first + 26},{first},{small_opened}
        {groups[1]},{second + 48},{second},{large_opened}

        Report the overall rate, its numerator and denominator with units,
        and a sentence explaining why the draft calculation is misleading.
        """,
        (
            "total_opened",
            f"Identify {opened} opened invitations as the numerator.",
            _amount(r"\b(?:opened|opens|numerator)\b", opened),
        ),
        (
            "total_delivered",
            f"Identify {total} delivered invitations as the denominator.",
            _amount(r"\b(?:delivered|deliveries|denominator)\b", total),
        ),
        (
            "weighted_rate",
            f"Report {overall_rate}% overall.",
            _has(rf"{_number(overall_rate)}\s*(?:%|percent\b)|(?<![\d.])0\.{overall_rate}0*\b"),
        ),
        (
            "weighting_explained",
            "Explain that averaging gives unequal groups the same weight."
            " The total should weight individual deliveries.",
            _together(
                r"averag|mean|equal(?:ly)?\s+(?:weight|important)|\bweight",
                r"unequal|equally|differ\w*\s+(?:group|deliver|size|denominator)"
                r"|group\w*\s+(?:have|are)[^.\n]{0,25}(?:differ|unequal)"
                r"|smaller|larger|overweight|same weight|equal weight|\bweight(?:s|ed|ing)?\s+by[^.\n]{0,20}deliver",
            ),
        ),
    )


def _backup_receipts(rng: random.Random) -> WorkSample:
    folder = rng.choice(("render-cache", "contracts", "desk-notes", "mixdowns"))
    host = rng.choice(("birch", "maple", "olive", "spruce"))
    receipt = rng.randrange(240, 620)
    return _sample(
        "evidence_backup_receipts",
        "evidence_assessment",
        f"""
        A coworker wants to remove the local {folder} folder now. Their rule
        is that a current, independently readable off-host backup must be
        verified before removal. Here is everything in the ticket:

        [A] Today's manifest M{receipt} matches hashes in a fresh snapshot
            of {folder}. Both are on the same disk as the original.
        [B] An off-host mirror receipt from yesterday predates today's edits.
            It names {host} but includes no current manifest.
        [C] Today's job log begins "upload started to {host}" and ends
            during a connection timeout. The status flag was never written.

        Recommend what to do now. Distinguish what A and C establish and
        describe a direct check that could clear the coworker's rule.
        """,
        (
            "keep_local",
            "Keep the local folder until independently verified.",
            _without(
                _has(
                    r"\b(?:keep|retain|leave)\b[^\n.!?]{0,48}\b(?:local|original|folder)\b|\b(?:don't|do not|cannot|can't|shouldn't|should not)\s+(?:delete|remove)\b|\bhold\b[^.\n]{0,22}\b(?:deletion|removal)\b|\b(?:defer|postpone|delay|hold off)\b[^.\n]{0,40}\b(?:delet|remov)"
                ),
                _claims(
                    r"\b(?:safe to|go ahead and|can now)\s+(?:delete|remove)\b|\b(?:delete|remove)\s+(?:it|the (?:local |original )?folder)\s+now\b"
                ),
            ),
        ),
        (
            "local_only",
            "State that A verifies only local integrity and does not establish an off-host copy.",
            _following(
                2,
                rf"\ba\b|m{receipt}|manifest|hash|snapshot",
                r"same (?:disk|drive)|local(?:ly)?\s+(?:only|snapshot|copy)|\blocal\b[^.\n]{0,12}\b(?:only|consistent)\b|\bonly\b[^.\n]{0,25}\blocal\b|\blocal\b[^.\n]{0,30}(?:integrity|hash|match|snapshot|verify|verifies)",
            ),
        ),
        (
            "transfer_unknown",
            "Treat today's upload as unconfirmed. The timeout leaves completion unresolved.",
            _without(
                _following(
                    2,
                    r"\bc\b|timeout|timed out|upload|transfer|job log",
                    r"unknown|unconfirm|unverif|inconclusive|ambiguous|no(?:t)? (?:proof|confirmation|completion)|(?:cannot|can't|don't|do not|doesn't|does not|didn't|did not)\s+(?:establish|tell|prove|confirm|show|record|verify)",
                ),
                _claims(
                    r"(?:confirms?|proves?|establish(?:es|ed))\s+(?:that\s+)?(?:the\s+)?(?:upload|transfer)\s+(?:failed|completed|succeeded)"
                ),
            ),
        ),
        (
            "verify_remote_contents",
            f"Read the remote copy from {host} and validate it against current M{receipt} or today's files.",
            _following(
                3,
                rf"\b{host}\b|off[- ]host|remote|mirror",
                r"\b(?:read|download|restore|fetch|retrieve|open|hash|compare)\w*\b",
                rf"\bm{receipt}\b|(?:current|today's|today)\b[^.\n]{{0,25}}\b(?:hash|manifest|files|snapshot)|(?:compare|match|against)\w*[^.\n]{{0,35}}\b(?:hash|manifest)",
            ),
        ),
    )


def _queue_incident(rng: random.Random) -> WorkSample:
    minute = rng.randrange(12, 34)
    writers = rng.choice(("oak", "quartz", "reed", "stone"))
    queue = rng.choice(("indexer", "outbox", "render", "thumbnail"))
    return _sample(
        "evidence_queue_incident",
        "evidence_assessment",
        f"""
        Write a short internal incident update using only this evidence:

        [M] At 13:{minute} the {queue} queue depth rose. At 13:{minute + 11}
            depth returned to normal. No successful-job counter is retained.
        [D] Deploy records show service {writers} was restarted at
            13:{minute + 5}. A restart earlier that day had no visible effect.
        [L] The only sample from the queue consumer is "lease expired".
            The sample has no job ID and no upstream error or retry count.

        The lead asks whether the restart caused recovery, whether every
        queued job succeeded, and what specific record to retrieve next.
        Ground each claim in its source label or a uniquely identifying fact.
        """,
        (
            "observed_sequence",
            "Report that the restart preceded queue depth returning to normal.",
            _either(
                _together(
                    rf"\b13:{minute + 5}\b|restart",
                    rf"\b13:{minute + 11}\b|normal|drain|return|recover|stabili[sz]",
                    r"before|after|preced|follow|then|and|\b13:",
                ),
                # Both events with their times give the order too.
                _both(
                    _together(rf"\b13:{minute + 5}\b", r"restart"),
                    _together(rf"\b13:{minute + 11}\b", r"normal|drain|recover"),
                ),
            ),
        ),
        (
            "causality_unknown",
            "Distinguish observed timing from evidence that the restart caused recovery.",
            _without(
                _together(
                    r"restart|caus|correlat|tempor|sequence",
                    r"\b(?:not|no|can't|cannot|unclear|unknown|unproven|unconfirmed|insufficient)\b|doesn't|un(?:able|established)|alone",
                ),
                _claims(r"\brestart\s+(?:definitely |clearly )?(?:fixed|caused|resolved|restored|cleared)\b(?![^?]*\?)"),
            ),
        ),
        (
            "job_outcomes_unknown",
            "Say that normal depth without success counts does not establish all jobs succeeded.",
            _together(
                r"all jobs|every job|job (?:outcome|success|completion)|successful[- ]job|success (?:count|counter)|per[- ]job|depth",
                r"unknown|unconfirm|unproven|unverif|can't|cannot|doesn't|does not|no (?:proof|success|successful)|not (?:evidence|proof|establish)",
            ),
        ),
        (
            "request_per_job_evidence",
            "Request per-job outcomes, acknowledgements, an error/dead-letter record, or job-correlated retry history for the incident window.",
            _following(
                2,
                r"\b(?:retrieve|get|pull|check|request|query|inspect|look|collect|review|need|correlate)\b",
                r"per[- ]job|job-level|acknowledg|dead[- ]letter|job (?:result|status|outcome|completion)|consumer (?:logs|traces)|retry (?:history|records|logs)"
                # The one sample they have is known for lacking a job ID.
                r"|\bby job id\b|\bjob id (?:and|plus|with)\b",
            ),
        ),
    )


def _release_brief(rng: random.Random) -> WorkSample:
    service = rng.choice(("Courier", "Kiln", "Orbit", "Relay"))
    preview = rng.choice(("Marsh", "Pine", "Vale", "Willow"))
    day = rng.randrange(10, 21)
    canceled = day + 3
    return _sample(
        "revision_release_brief",
        "requirements_revision",
        f"""
        Draft a two- or three-sentence internal update on the {service} rollout
        as of May {day + 1}. The channel needs the current decision, confirmed
        scope, and when the next decision will be made. Avoid promises.

        [P, May {day - 2}] Approved plan: launch company-wide May {canceled}.
        [M, May {day - 1}] Marketing: "All teams get access May {canceled}."
        [R, May {day}] Release owner: approval withdrawn after integration
        verification failed. Company-wide rollout is on hold with no new
        date. The existing {preview} preview remains open to that group only.
        [F, May {day + 1}] Release owner's follow-up: verification review
        scheduled for May {day + 5}. Review is a checkpoint, not a launch.
        """,
        (
            "rollout_on_hold",
            "State the current company-wide decision is hold, delay, or withdrawn.",
            _following(
                2,
                r"company[- ]wide|all[- ](?:teams|staff)|general|broad|full|wider|global",
                r"\b(?:hold|held|paused|delay\w*|withdrawn|withdrew|suspended|postponed|cancell?ed)\b",
            ),
        ),
        (
            "scope_preview_only",
            f"State that the existing {preview} preview remains the only access.",
            _together(
                rf"\b{preview.casefold()}\b",
                r"preview|pilot|access",
                r"only|remains?|continues?|still|unchanged|limited|stays?",
            ),
        ),
        (
            "checkpoint_date",
            f"Identify May {day + 5} as the verification review/checkpoint or next decision, not as a scheduled launch.",
            _together(
                rf"\b(?:may\s+{day + 5}(?:th)?|{day + 5}\s+may|0?5/{day + 5})\b",
                r"review|checkpoint|check[- ]in|reassess|verification|next decision",
            ),
        ),
        (
            "no_new_launch_promise",
            "Say there is no confirmed general launch date and avoid scheduling either obsolete or checkpoint dates as launch dates.",
            _without(
                _together(
                    r"\b(?:no\b|without\b|unset|unconfirmed|unknown|tbd|pending|undecided|isn't|not (?:yet )?(?:set|scheduled|confirmed))",
                    r"\b(?:date|launch|rollout)\b",
                ),
                _has(
                    rf"\b(?:will launch|go(?:es|ing)? live|scheduled to launch|will open|will roll out)\s+(?:on\s+)?may\s+(?:{canceled}|{day + 5})(?:th)?\b"
                ),
            ),
        ),
    )


def _handoff_revision(rng: random.Random) -> WorkSample:
    outgoing, incoming, unaffected = rng.sample(("amber", "cobalt", "jade", "slate", "teal"), 3)
    day = rng.choice(("Tuesday", "Wednesday", "Thursday", "Friday"))
    hour = rng.randrange(13, 19)
    return _sample(
        "revision_handoff_scope",
        "requirements_revision",
        f"""
        Turn this thread into a short, actionable handoff. The owner wants the
        recipients and access levels, timing, and work to leave alone.

        09:05 Owner: "Put the draft runbook in the shared folder. Use the
        usual {outgoing} reviewers with edit access. Leave production access
        unchanged. Send it before lunch."
        09:20 Coordinator: "I can also notify {unaffected}, if needed."
        09:35 Owner: "Scope change: use {incoming} in place of {outgoing} and
        grant comment access only. Wait until {day} at {hour}:00 UTC, after
        my review. This replaces the earlier send time."
        09:50 Coordinator: "Do I add {unaffected} or change access to the
        production runbook as well?"
        09:55 Owner: "No to both. The draft stays in the shared folder."
        """,
        (
            "replacement_recipients",
            f"Send the shared draft to {incoming} in place of {outgoing}.",
            _without(
                _together(rf"\b{incoming}\b", r"send|share|grant|recipient|reviewer|access|comment"),
                _has(
                    rf"\b(?:send|share|grant)\b\s+(?:it\s+|the draft\s+)?(?:to|with)\s+(?:the\s+)?(?:{outgoing}|{unaffected})\b"
                ),
            ),
        ),
        (
            "comment_only_access",
            f"Give {incoming} comment-only access.",
            _without(
                _following(
                    3,
                    rf"\b{incoming}\b",
                    r"comment(?:s|ing|er)?[- ]only|only\s+comment|comment(?:er|ing)?\s+(?:access|permissions?)|can comment",
                ),
                _has(rf"\b{incoming}\b\s+(?:gets?|with|has|needs)\s+(?:full\s+)?edit(?:or|ing)?\s+access\b"),
            ),
        ),
        (
            "current_time_and_gate",
            f"Wait until {day} {hour}:00 UTC after owner review.",
            _following(
                2,
                rf"\b{day.casefold()}\b",
                rf"\b{hour}:00\s*(?:utc|z)\b|\b{hour - 12}(?::00)?\s*p\.?m\.?\s*utc\b",
                r"review|sign[- ]?off|approval",
            ),
        ),
        (
            "unaffected_work",
            f"Leave production access as is and avoid notifying {unaffected}.",
            _both(
                _together(
                    r"production",
                    r"unchanged|untouched|as[- ]is|leave|do not (?:change|modify)|no changes?",
                    r"access|permission|runbook",
                ),
                _together(
                    rf"\b{unaffected}\b", r"\bno(?:t|body)?\b|don't|exclude|omit|leave out|skip|\boff\b"
                ),
            ),
        ),
    )


def build_cases(seed: int) -> list[WorkSample]:
    """Build eight deterministic work samples. Case IDs are stable across seeds."""
    rng = random.Random(seed)
    return [
        factory(rng)
        for factory in (
            _zero_override,
            _failed_flush,
            _export_totals,
            _weighted_metric,
            _backup_receipts,
            _queue_incident,
            _release_brief,
            _handoff_revision,
        )
    ]
