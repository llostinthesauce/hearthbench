"""Rebuild local work scorecards, create anonymous comparisons, or tally saved votes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import statistics

from benchmark_profiles import _quantile, bootstrap_bradley_terry, build_pairwise_records


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def summarize(rows):
    clean = [r for r in rows if r["status"] == "ok" and r["score"] is not None]
    groups = defaultdict(list)
    for r in clean:
        groups[r["category"]].append(r["score"])
    by_category = {k: statistics.mean(v) for k, v in groups.items()}
    tools = [r for r in clean if r["category"] == "tool_workflows"]
    projects = [r for r in clean if r["category"] == "pi_workspace"]
    return dict(
        scored=len(clean),
        strict=sum(bool(r["strict"]) for r in clean),
        truncated=sum(r["status"] == "truncated" for r in rows),
        errors=sum(r["status"] not in ("ok", "truncated") for r in rows),
        macro=statistics.mean(by_category.values()) if by_category else None,
        categories=by_category,
        workflows=len(tools),
        actions_and_values=sum(all(r["checks"].values()) for r in tools),
        machine_ready=sum(bool(r["strict"]) for r in tools),
        pi_projects=len(projects),
        pi_files_complete=sum(bool(r["checks"]["inspected_files"]) for r in projects),
        format_misses=sum(r["format_ok"] is False for r in clean),
        median_s=statistics.median(r["seconds"] for r in clean) if clean else None,
        total_s=sum(r["seconds"] for r in rows),
        tokens=sum(r["generated"] for r in rows),
    )


def paired(rows):
    def by_key(run):
        result = {(r["trial"], r["id"]): r for r in run}
        if len(result) != len(run):
            raise ValueError("Duplicate work case in one model run")
        return result

    left, right = map(by_key, rows)
    matches = []
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        if any(a[k] != b[k] for k in ("prompt", "seed", "category", "rubric")) or a.get(
            "fixture_sha256"
        ) != b.get("fixture_sha256"):
            raise ValueError(f"Work fixtures differ for {key}")
        if all(r["status"] == "ok" and r["score"] is not None for r in (a, b)):
            matches.append((a, b))
    return matches


def delta(pairs, seed, samples=2000):
    """Paired A minus B. Resample whole task families within each category."""
    grouped = defaultdict(lambda: defaultdict(list))
    for a, b in pairs:
        grouped[a["category"]][a["id"]].append(a["score"] - b["score"])
    if not grouped:
        return None
    values = [[statistics.mean(task) for task in group.values()] for group in grouped.values()]
    rng = random.Random(seed)
    point = statistics.mean(statistics.mean(group) for group in values)
    draws = [
        statistics.mean(statistics.mean(rng.choices(g, k=len(g))) for g in values) for _ in range(samples)
    ]
    return dict(n=len(pairs), difference=point, low=_quantile(draws, 0.025), high=_quantile(draws, 0.975))


def blind_bundle(output, names, pairs, seed):
    # The human sees only the prompt and final text, never IDs, scores or scratchpads.
    eligible = {
        f"{a['trial']}/{a['id']}": (a, b)
        for a, b in pairs
        if a["category"] not in ("tool_workflows", "pi_workspace")
        and a["answer"].strip()
        and b["answer"].strip()
    }
    if not eligible:
        return
    deck = []
    records = build_pairwise_records(names, list(eligible), seed=seed)
    for record in records:
        a, b = eligible[record["prompt_id"]]
        texts = dict(zip(names, (a["answer"], b["answer"])))
        deck.append(
            dict(prompt=a["prompt"], **{c: texts[n] for c, n in record["model_by_candidate"].items()})
        )
    # Separate each original from its mirrored control.
    order = list(range(0, len(deck), 2))
    random.Random(seed + 1).shuffle(order)
    order += [i + 1 for i in order]
    cards = [deck[i] for i in order]
    bundle = sha256(json.dumps(cards, sort_keys=True).encode()).hexdigest()[:16]
    save(output / "answer-key.json", {"bundle": bundle, "records": [records[i] for i in order]})
    embedded = json.dumps(dict(bundle=bundle, cards=cards)).replace("<", "\\u003c")
    html = Path(__file__).with_name("work_review.html").read_text()
    (output / "review.html").write_text(html.replace("__WORK_DATA__", embedded))


def tally(output, file):
    key = json.loads((output / "answer-key.json").read_text())
    answers = json.loads(file.read_text())
    records = key["records"]
    if key["bundle"] != answers.get("bundle") or len(records) != len(answers["votes"]):
        raise ValueError("Votes do not match this set of responses")
    paired_votes = defaultdict(list)
    completed = []
    for record, vote in zip(records, answers["votes"], strict=True):
        if vote not in (None, "A", "B", "tie", "neither"):
            raise ValueError("Unknown vote")
        if vote in (None, "neither"):
            continue
        record["winner"] = vote
        # Group all repeats of a prompt for the bootstrap.
        task = record["prompt_id"]
        paired_votes[task].append(record["model_by_candidate"].get(vote, vote))
        completed.append({**record, "prompt_id": task.split("/", 1)[-1]})
    both = [v for v in paired_votes.values() if len(v) == 2]
    results = dict(
        votes=len(completed),
        neither=answers["votes"].count("neither"),
        position_controls=len(both),
        disagreements=sum(a != b for a, b in both),
        preferences=bootstrap_bradley_terry(completed, samples=1000),
    )
    save(output / "preferences.json", results)
    print(json.dumps(results, indent=2))


def review_card(row):
    """Separate subjective reading from recorded actions and automatic scores."""
    if row["category"] == "tool_workflows" or row["status"] != "ok" or row["score"] is None:
        return None
    digest = sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return dict(
        token=digest,
        prompt=row["prompt"],
        answer=row["answer"],
        rubric=row["rubric"],
        checks={k: None for k in row["rubric"]},
        note="",
    )


def adjudicate(output, datasets, file):
    """Require every eligible answer. Keep the original measurements intact."""
    packet = json.loads(file.read_text())
    reviewer = packet.get("reviewer", "")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Name the reviewer or review method")
    pending = {c["token"]: c for c in packet["cards"]}
    if len(pending) != len(packet["cards"]):
        raise ValueError("Duplicate review card")
    results, decisions = {}, []
    for rows in datasets:
        reviewed = []
        for row in rows:
            card = review_card(row)
            if not card:
                reviewed.append(row)
                continue
            vote = pending.pop(card["token"], None)
            if not vote or any(card[k] != vote.get(k) for k in ("prompt", "answer", "rubric")):
                raise ValueError("Missing or mismatched review card")
            scored = vote.get("checks", {})
            if (
                not isinstance(scored, dict)
                or scored.keys() != card["checks"].keys()
                or any(type(v) is not bool for v in scored.values())
                or not isinstance(vote.get("note"), str)
                or not vote["note"].strip()
            ):
                raise ValueError("Each rubric check needs a boolean and each answer needs a note")
            checks = {**row["checks"], **scored}
            score = sum(checks.values()) / len(checks)
            reviewed.append(
                dict(row, score=score, checks=checks, strict=score == 1 and row["format_ok"] is not False)
            )
            decisions.append(
                dict(
                    model=row["model"],
                    trial=row["trial"],
                    id=row["id"],
                    auto=row["score"],
                    reviewed=score,
                    note=vote["note"],
                    checks=checks,
                )
            )
        if reviewed:
            results[reviewed[0]["model"]] = summarize(reviewed)
    if pending:
        raise ValueError("Unmatched review cards")
    save(output / "reviewed.json", dict(reviewer=reviewer, models=results, decisions=decisions))
    lines = [
        "# Reviewed rubric",
        "",
        reviewer,
        "",
        "The original [automatic report](README.md) stays separate. Tool actions, file reads, "
        "format checks and completion status remain fixed. These judgments do not count as preference votes.",
        "",
        "| Model | Reviewed rubric | All measured checks |",
        "|---|---:|---:|",
    ]
    for name, data in results.items():
        if data["scored"]:
            lines.append(f"| {name} | {data['macro']:.1%} | {data['strict']}/{data['scored']} |")
    for name in results:
        lines += ["", f"## {name}", ""]
        for d in decisions:
            if d["model"] == name:
                lines.append(
                    f"- Round {d['trial'] + 1} · **{d['id']}** · {d['auto']:.0%} → {d['reviewed']:.0%} · {d['note']}"
                )
    (output / "reviewed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:10]))


def challenge_review(row):
    """Give separate content credit only for a single unambiguous Markdown wrapper."""
    if row["status"] != "ok" or row["strict"] or row["category"] not in {
        "aime", "mmlu_pro", "swe_patch", "livecodebench_trace",
    }:
        return row
    text = row["answer"].strip()
    match = re.fullmatch(r"```(?:json|python|py)?[ \t]*\r?\n(.+?)\r?\n```", text, re.S)
    if not match:
        match = re.fullmatch(r"\*\*(.+?)\*\*|`([^`]+)`", text)
    if not match:
        return row
    value = (match[1] or match[2]).strip()
    if row["category"] == "livecodebench_trace":
        try:
            value = json.dumps(json.loads(value))
        except (ValueError, RecursionError):
            return row
    if row["category"] == "aime" and re.fullmatch("[0-9]{1,3}", value):
        value = str(int(value))
    if value != row["rubric"]["answer"]:
        return row
    return dict(row, score=1.0, checks={"answer": True}, format_ok=False, strict=False)


def regrade(row):
    """Grade a saved prose answer again with the current checks, so runs from any date compare. Files aren't changed."""
    from evals.offline import work_samples

    if row["status"] != "ok" or row["category"] in ("tool_workflows", "pi_workspace"):
        return row
    sample = next((s for s in work_samples.build_cases(row["seed"])
                   if (s.case_id, s.prompt) == (row["id"], row["prompt"])), None)
    if sample is None:  # an earlier wording of the task
        return row
    checks = sample.grade(row["answer"])
    score = sum(checks.values()) / len(checks)
    return dict(row, checks=checks, rubric=sample.rubric, score=score,
                strict=score == 1 and row["format_ok"] is not False)


def report(output: Path, review=None):
    manifest = json.loads((output / "manifest.json").read_text())
    challenge = manifest.get("suite") == "challenge-v1"
    results = {}
    datasets = []
    lines = [
        "# Local challenge benchmark" if challenge else "# Local work benchmark",
        "",
        f"{manifest['suite'] if challenge else 'Work v1'} · seed {manifest['seed']} · {manifest['repeats']} round(s) · {manifest['tasks']} planned tasks per model",
        "",
        "| Model | State | Scored | Automatic rubric | All measured checks | Format misses | Cut short | Median time |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in manifest["runs"]:
        name, path = run["model"], output / run["path"]
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if any(r["model"] != name for r in rows):
            raise ValueError("Unexpected model in results")
        ids = {(r["trial"], r["id"]) for r in rows}
        if len(ids) != len(rows) or any(
            not 0 <= r["trial"] < manifest["repeats"]
            or r["id"] not in manifest["case_ids"]
            or r["seed"] != manifest["seed"] + r["trial"]
            for r in rows
        ):
            raise ValueError("Duplicate or unexpected work case in results")
        if challenge:
            rows = [challenge_review(row) for row in rows]
        datasets.append(rows)
        data = summarize(rows)
        results[name] = data
        n = data["scored"]
        state = run["status"] if run["status"] != "complete" or n == manifest["tasks"] else "partial"
        pct = f"{data['macro']:.1%}" if n else "—"
        median = f"{data['median_s']:.1f}s" if n else "—"
        lines.append(
            f"| [{name}]({run['path']}) | {state} | {n}/{manifest['tasks']} | {pct} | "
            f"{data['strict']}/{n} | {data['format_misses']} | {data['truncated']} | {median} |"
        )
    if challenge:
        if review:
            raise ValueError("Challenge grading uses fixed reference answers and simulated actions")
        if len(datasets) == 2:
            paired(datasets)
        lines += ["", "The rubric accepts a single Markdown wrapper around a correct answer. "
                  "Strict passes require the requested format. Raw records retain the original exact grade.",
                  "", "## Per-task results", "",
                  "| Model | Round | Task | Outcome | Seconds | Generated tokens |",
                  "|---|---:|---|---|---:|---:|"]
        for name, rows in zip(results, datasets):
            for r in rows:
                outcome = r["status"]
                if outcome == "ok":
                    outcome = "pass" if r["strict"] else "miss" if r["score"] != 1 else "format"
                lines.append(f"| {name} | {r['trial']+1} | {r['id']} | {outcome} | "
                             f"{r['seconds']:.1f} | {r['generated']} |")
        lines += ["", "Public question samples, exact-line SWE repairs and two simulated tool workflows. "
                  "These are local diagnostics. Official leaderboard scores require their original harnesses. "
                  "Cut-short and failed requests are excluded from the rubric. See the raw JSONL for answers."]
        save(output / "summary.json", {"models": results})
        (output / "README.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:9]))
        return
    if review:
        adjudicate(output, datasets, review)
        return
    cards = [c for rows in datasets for row in rows if (c := review_card(row))]
    random.Random(manifest["seed"]).shuffle(cards)
    save(output / "rubric-blank.json", dict(reviewer="", cards=cards))
    info = {"models": results}
    lines += [
        "",
        "## Observed behavior",
        "",
        "| Model | Correct tool actions and values | Also valid bare JSON | Pi read all requested files |",
        "|---|---:|---:|---:|",
    ]
    for name, data in results.items():
        tools = data["workflows"]
        projects = data["pi_projects"]
        lines.append(
            f"| {name} | {data['actions_and_values']}/{tools} | {data['machine_ready']}/{tools} | "
            f"{data['pi_files_complete']}/{projects} |"
        )
    lines += ["", "Automated prose checks are provisional. Read the answers before choosing a model."]
    if len(datasets) == 2:
        pairs = paired(datasets)
        stats = delta(pairs, manifest["seed"])
        info["paired"] = stats
        if stats:
            lines += [
                "",
                f"Automatic rubric, first model minus second across {stats['n']} matched tasks "
                f"**{100 * stats['difference']:+.1f} points**. The 95% paired bootstrap range is "
                f"{100 * stats['low']:+.1f} to {100 * stats['high']:+.1f} points. "
                "The range describes only these task families and does not capture grading errors.",
            ]
        blind_bundle(output, list(results), pairs, manifest["seed"])
        if (output / "review.html").exists():
            lines += [
                "",
                "[Review anonymous answers](review.html) · Personal preferences are scored separately when you vote.",
            ]
    lines += [
        "",
        "## Rubric by category",
        "",
        "| Category | " + " | ".join(results) + " |",
        "|---|" + "---:|" * len(results),
    ]
    for group in sorted({k for data in results.values() for k in data["categories"]}):
        scores = [
            f"{d['categories'][group]:.1%}" if group in d["categories"] else "—" for d in results.values()
        ]
        lines.append("| " + group.replace("_", " ") + " | " + " | ".join(scores) + " |")
    lines += [
        "",
        "Each task earns a fraction of named checks. Categories count equally. Strict passes require "
        "all measured checks, including bare JSON for tool workflows. Prose length and style need review. "
        "Transport errors and truncation stay visible and unscored. "
        "Times include the entire tool loop and Pi startup for Pi tasks. Each model used its local serving recipe.",
        "",
        "## Review queue",
        "",
        "Rule-based grading can miss valid wording and contradictions. "
        "Use a copy of the [anonymous rubric sheet](rubric-blank.json) to assess every prose and Pi answer. "
        "The list below shows automatic misses.",
        "",
    ]
    for name, rows in zip(results, datasets):
        for r in rows:
            if r["strict"]:
                continue
            missed = [k for k, v in r["checks"].items() if not v]
            if r["format_ok"] is False:
                missed.append("format")
            lines.append(
                f"- {name} · round {r['trial'] + 1} · {r['id']} · {', '.join(missed) or r['status']}"
            )
    save(output / "summary.json", info)
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--votes", type=Path)
    mode.add_argument("--review", type=Path, help="Completed copy of rubric-blank.json")
    args = parser.parse_args()
    if args.votes:
        tally(args.directory, args.votes)
    else:
        report(args.directory, args.review)
