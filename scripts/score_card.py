#!/usr/bin/env python3
"""Draw docs/images/scorecard.png, the picture of the Hearthbench scores in the README.

It uses the same stored runs and the same published list as `llm results`, so it can't show a model the
results page wouldn't. Run it after `llm results` when a score changes:

  .venv/bin/python scripts/score_card.py

The picture is an HTML page photographed by headless Chrome. Set CHROME to use another Chromium.
"""
from __future__ import annotations

import argparse
import html
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import hearth_score  # noqa: E402
import results_log  # noqa: E402

TARGET = results_log.ROOT / "docs" / "images" / "scorecard.png"
MOST = 6                                    # more columns than this stop being readable in a README
WIDTH, SCALE = 1000, 2                      # a README shrinks pictures, so a narrow one keeps its text readable
SIDE, EDGE, PLOT = 224, 40, 300             # label column, page margin, height of the score plot
ABOUT = {
    "work": "Code review, data, evidence",
    "hard": "Agent, logic and math problems",
    "tools": "Tool calls and multi-step jobs",
    "challenge": "From public benchmarks",
    "basics": "Reasoning, long documents",
}
CHROMES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "/Applications/Chromium.app/Contents/MacOS/Chromium", "google-chrome", "chromium", "chrome")

STYLE = """
:root { --slate: #27343b; --lift: #2f3e46; --line: #41525b; --track: #41525b; --ash: #93a4ac;
        --text: #f4f6f6; --quiet: #b3c0c6; --ember: #f28a30; --coal: #8a3b22; }
* { box-sizing: border-box; margin: 0; }
body { width: WIDTHpx; background: var(--slate); color: var(--text); padding: 40px EDGEpx 34px;
       font: 500 16px/1.35 "Avenir Next", "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
h1 { font-size: 42px; font-weight: 700; line-height: 1.1; letter-spacing: -0.012em; }
.intro { color: var(--quiet); font-size: 18px; margin-top: 8px; }
.row { display: grid; grid-template-columns: SIDEpx repeat(COUNT, 1fr); }
.heads { margin-top: 30px; align-items: end; }
.heads b { display: block; font-size: 17px; font-weight: 700; line-height: 1.2; }
.heads span, .about { color: var(--quiet); font-size: 14.5px; }
.heads > div, .cell { padding-left: 14px; }
.plot { position: relative; height: PLOTpx; margin-top: 16px; }
.plot svg { position: absolute; inset: 0; }
.note { position: absolute; left: 0; top: 0; width: 186px; text-wrap: balance; }
.note b { display: block; font-size: 19px; font-weight: 700; margin-bottom: 4px; }
.table { margin-top: 20px; }
.table .row { padding: 11px 0 12px; border-top: 1px solid var(--line); align-items: center; }
.name { font-size: 17.5px; font-weight: 600; line-height: 1.25; }
.value { font-size: 21px; font-weight: 500; line-height: 1.2; }
.best .value { font-weight: 700; }
.meter { height: 6px; width: 112px; margin-top: 6px; border-radius: 3px; background: var(--track); }
.meter i { display: block; height: 6px; border-radius: 3px; background: var(--ash); }
.best .meter i { background: var(--ember); }
.table .plain { padding: 7px 0 8px; }
.plain .value { font-size: 18px; }
.unit { color: var(--quiet); font-size: 14.5px; font-weight: 500; }
.foot { display: flex; justify-content: space-between; gap: 40px; margin-top: 0; padding-top: 18px;
        border-top: 1px solid var(--line); color: var(--quiet); font-size: 14.5px; }
.key { display: inline-block; width: 22px; height: 6px; border-radius: 3px; background: var(--ember);
       margin-right: 8px; vertical-align: 2px; }
"""


def plot(runs: list[dict]) -> str:
    """Every score with its range, on one scale, above the column it belongs to."""
    low = min(50, int(min(r["score"] - r["margin"] for r in runs) // 10 * 10))
    low = max(low, 0)
    inner, top, foot = WIDTH - 2 * EDGE, 12, 12

    def y(value: float) -> float:
        return top + (100 - min(max(value, low), 100)) / (100 - low) * (PLOT - top - foot)

    out = [f'<svg width="{inner}" height="{PLOT}" viewBox="0 0 {inner} {PLOT}">']
    glow = '<stop offset="0" stop-color="var(--coal)"/><stop offset="{}" stop-color="var(--ember)"/><stop offset="1" stop-color="var(--coal)"/>'
    for tick in range(low, 101, 10):
        out.append(f'<line x1="{SIDE}" x2="{inner}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="var(--line)"/>'
                   f'<text x="{SIDE - 12}" y="{y(tick) + 5:.1f}" text-anchor="end" font-size="14.5" '
                   f'fill="var(--quiet)">{tick}</text>')
    step = (inner - SIDE) / len(runs)
    for n, run in enumerate(runs):
        x, high, base = SIDE + step * n + 25, y(run["score"] + run["margin"]), y(run["score"] - run["margin"])
        middle = (y(run["score"]) - high) / (base - high) if base > high else 0.5
        out.append(f'<linearGradient id="glow{n}" x1="0" x2="0" y1="0" y2="1">{glow.format(f"{middle:.3f}")}</linearGradient>'
                   f'<rect x="{x - 11:.1f}" y="{high:.1f}" width="22" height="{base - high:.1f}" rx="11" fill="url(#glow{n})"/>'
                   f'<circle cx="{x:.1f}" cy="{y(run["score"]):.1f}" r="6" fill="var(--text)"/>'
                   f'<text x="{x + 22:.1f}" y="{y(run["score"]) + 17:.1f}" font-size="50" font-weight="700" '
                   f'fill="var(--text)" stroke="var(--slate)" stroke-width="8" paint-order="stroke" '
                   f'letter-spacing="-1">{run["score"]:.0f}</text>')
    return "".join(out) + "</svg>"


def card(runs: list[dict]) -> str:
    """The page to photograph."""
    text = html.escape
    tasks = sum(part.tasks for part in hearth_score.PARTS)

    def row(kind: str, name: str, about: str, cells: list[str]) -> str:
        return (f'<div class="row {kind}"><div><div class="name">{text(name)}</div><div class="about">{text(about)}'
                f'</div></div>{"".join(cells)}</div>')

    rows = []
    for group, title in hearth_score.GROUPS.items():
        shares = [round(100 * run["groups"][group]) for run in runs]
        rows.append(row("", title, ABOUT[group], [
            f'<div class="cell{" best" if share == max(shares) else ""}"><div class="value">{share}%</div>'
            f'<div class="meter"><i style="width:{share}%"></i></div></div>' for share in shares]))

    def plain(name: str, about: str, values: list[tuple[str, str]]) -> str:
        return row("plain", name, about, [f'<div class="cell"><span class="value">{text(value)}</span> '
                                          f'<span class="unit">{text(unit)}</span></div>' for value, unit in values])

    rates = [run["speed"].get("output_tokens_per_second") for run in runs]
    rows += [
        plain("Speed", "Doesn't count towards the score", [(f"{rate:.0f}", "tokens/s") if rate else ("—", "") for rate in rates]),
        plain("Full run", f"Time for all {tasks} tasks", [(results_log.duration(run["seconds"]), "") for run in runs]),
        plain("Size", "Weights on disk", [(f"{run['build'].gb:.0f}", "GB") if run["build"].gb else ("—", "") for run in runs]),
    ]
    heads = "".join(f'<div><b>{text(run["build"].model)}</b><span>{text(run["build"].build)}</span></div>' for run in runs)
    style = STYLE
    for word, value in (("WIDTH", WIDTH), ("EDGE", EDGE), ("SIDE", SIDE), ("PLOT", PLOT), ("COUNT", len(runs))):
        style = style.replace(word, str(value))
    tested = results_log.day_text(max(run["date"] for run in runs))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Hearthbench version 1</title>
<style>{style}</style><body>
<h1>Hearthbench version 1</h1>
<p class="intro">{tasks} tasks graded by code, each model at its highest thinking level, on one MacBook Pro (M5 Pro, 64 GB).</p>
<div class="row heads"><div></div>{heads}</div>
<div class="plot"><div class="note"><b>Score out of 100</b><span class="about">Bars show the likely range. Where two overlap, call it a tie.</span></div>{plot(runs)}</div>
<div class="table">{"".join(rows)}</div>
<div class="foot"><span><i class="key"></i>Best in the row</span><span>Last tested {text(tested)}</span><span>github.com/llostinthesauce/hearthbench</span></div>
</body></html>"""


def chrome() -> str:
    for name in filter(None, (os.environ.get("CHROME"), *CHROMES)):
        if found := shutil.which(name):
            return found
    raise SystemExit("Chrome isn't installed. Set CHROME to a Chromium program.")


def photograph(page: str, target: Path, width: int = WIDTH) -> None:
    """Photograph the page at its own height."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder, "card.html")

        def run(*options: str) -> str:
            return subprocess.run(
                [chrome(), "--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                 f"--user-data-dir={folder}/profile", f"--force-device-scale-factor={SCALE}", *options, source.as_uri()],
                check=True, capture_output=True, text=True, timeout=60).stdout

        source.write_text(page.replace("</body>", "<script>document.title='height='+Math.ceil("
                                       "document.body.getBoundingClientRect().height)</script></body>"))
        height = int(run("--dump-dom", f"--window-size={width},900").split("<title>height=")[1].split("<")[0])
        source.write_text(page)
        shot = Path(folder, "card.png")
        run(f"--screenshot={shot}", f"--window-size={width},{height}")
        size = struct.unpack(">II", shot.read_bytes()[16:24])
        if size != (width * SCALE, height * SCALE):
            raise SystemExit(f"Chrome drew {size[0]} by {size[1]} pixels, not {width * SCALE} by {height * SCALE}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shot, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=results_log.RESULTS, help="Folder of stored runs (default: results/)")
    parser.add_argument("--output", type=Path, default=TARGET, help="Where to write the picture")
    args = parser.parse_args(argv)
    catalog = results_log.Catalog()
    if claimed := results_log.claimed_locally(catalog):
        raise SystemExit("Nothing drawn. These published builds are also in the local catalog:\n  " + "\n  ".join(claimed))
    runs = [run for run in results_log.best_known(results_log.Store(args.results, catalog)) if run["complete"]][:MOST]
    if not runs:
        raise SystemExit("No model has finished a score run yet.")
    photograph(card(runs), args.output)
    print(f"Drew {len(runs)} models in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
