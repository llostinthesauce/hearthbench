#!/usr/bin/env python3
"""Draw docs/images/v2.png, the README's picture of score version 2, and docs/index.html, an interactive version.

It uses the same stored runs and the same published list as `llm results`. Only the numbers named in
`numbers` go into the page: no answers, prompts, file names or tool calls. Run it after `llm results`:

  .venv/bin/python scripts/score_page.py

The page is one file with nothing to download, so it also opens straight from disk.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import results_log  # noqa: E402
import score_card  # noqa: E402
import short_score  # noqa: E402

TEMPLATE = Path(__file__).with_name("score_page.html")
PAGE = results_log.ROOT / "docs" / "index.html"
PICTURE = results_log.ROOT / "docs" / "images" / "v2.png"
WIDTH = 1000                                # a README shrinks pictures, so a narrower one keeps its text readable
ABOUT = {
    "records": "Work out one trading day from a messy till log with voids, refunds and three time zones.",
    "changes": "Follow a thread where the plan keeps changing and only one person's word counts.",
    "evidence": "Say what a log with a hole in it proves, rules out and leaves open.",
    "instructions": "Write five lines that follow every rule, such as word counts and a letter to avoid.",
    "trace": "Work out what a short Python program leaves behind, without running it.",
    "bug": "Find the one wrong line, and say which inputs it breaks.",
    "machine": "Design a state machine that accepts exactly the right strings. It's tested by running it.",
    "counting": "Count arrangements exactly, such as hands of cards or seats at a round table.",
    "logic": "Find every finishing order that fits a set of clues.",
    "tools": "Reserve stock for a shop's orders through tool calls, in the right order and without double booking.",
    "agent": "Repair a setting or trace a fact in a small simulated repository, within the rules.",
    "document": "Total up entries scattered through a very long document, with later corrections applied.",
}

# Things about the stored runs that a reader would otherwise get wrong.
NOTES = {
    "Qwen3.8-27B-Q5_K_M.gguf": "Qwen3.8 27B ran at about half speed for two hours of its low level, for reasons I "
                               "couldn't find, so that time is too long. The score isn't affected.",
    "gemma-4-E4B-it-MLX-4bit": "Gemma 4 E4B often started thinking again partway through tool and agent tasks, even "
                               "with thinking off.",
}
# Levels whose time is too long to trust, starred wherever the time shows.
SLOW = {"Qwen3.8-27B-Q5_K_M.gguf": "low"}


def numbers(runs: list[dict]) -> dict:
    """Everything the page knows."""
    def question(rows: list[dict], kind: str, number: int):
        row = next((r for r in rows if r["kind"] == kind and r["round"] == number
                    and r["status"] in short_score.bench_score.score.FINISHED), None)
        return row and [round(row["credit"], 3), round(row["seconds"]), row["generated"], row["thinking_chars"],
                        int(row["status"] == "truncated")]

    models = []
    for run in runs:
        levels = []
        for level, result in run["levels"].items():
            rows = run["rows"][level]
            levels.append(dict(
                name=results_log.LEVELS[level], slow=int(SLOW.get(run["build"].file) == level), score=round(result["score"], 2),
                margin=result["margin"] and round(result["margin"], 2), rounds=result["rounds"], asked=result["asked"],
                seconds=round(result["seconds"]), tokens=result["generated"], cut=result["cut_off"],
                kinds={kind: round(share, 4) for kind, share in result["kinds"].items()},
                questions={kind: [question(rows, kind, number) for number in range(run["planned"])]
                           for kind in short_score.KINDS}))
        build = run["build"]
        models.append(dict(name=build.model, short=re.sub(r"^Muse Glimmer", "Muse", build.model), build=build.build,
                           levels=levels))
    return dict(
        models=models, rounds=max(run["planned"] for run in runs), limit=short_score.REPLY_TOKENS,
        notes=[NOTES[run["build"].file] for run in runs if run["build"].file in NOTES],
        tested=results_log.day_text(max(run["date"] for run in runs)),
        groups=[dict(title=title, kinds=[dict(id=kind, title=name, about=ABOUT[kind]) for kind, name in kinds.items()])
                for title, kinds in short_score.GROUPS.items()])


def page(runs: list[dict], still: bool = False) -> str:
    data = json.dumps(numbers(runs), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    text = TEMPLATE.read_text().replace("/*DATA*/null", data)
    return text.replace("<body>", '<body class="still">') if still else text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=results_log.RESULTS, help="Folder of stored runs (default: results/)")
    parser.add_argument("--no-picture", action="store_true", help="Only write the page")
    args = parser.parse_args(argv)
    catalog = results_log.Catalog()
    if claimed := results_log.claimed_locally(catalog):
        raise SystemExit("Nothing written. These published builds are also in the local catalog:\n  " + "\n  ".join(claimed))
    runs = results_log.short_runs(results_log.Store(args.results, catalog))
    if not runs:
        raise SystemExit("No model has finished a round of version 2 yet.")
    PAGE.write_text(page(runs))
    if not args.no_picture:
        score_card.photograph(page(runs, still=True), PICTURE, WIDTH)
    print(f"Wrote {len(runs)} models to {PAGE.relative_to(results_log.ROOT)}"
          + ("" if args.no_picture else f" and {PICTURE.relative_to(results_log.ROOT)}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
