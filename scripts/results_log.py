#!/usr/bin/env python3
"""Rebuild docs/RESULTS.md and the README results table from stored runs.

    llm results            # rewrite both from results/
    llm results --check    # exit 1 if either is out of date

Runs are found by the shape of their files, so a new run shows up on the next
rebuild. The raw files are only read, never changed.

Only builds listed in configs/results_models.json are published. Matching is
exact and anything unlisted is skipped. The page is checked against the same
list before it is written, so a model that isn't on it stops the build.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import NamedTuple

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hearth_score  # noqa: E402
import short_score  # noqa: E402
import work_report  # noqa: E402

BUILDS = ROOT / "configs" / "results_models.json"
RESULTS = ROOT / "results"
PAGE = ROOT / "docs" / "RESULTS.md"
README = ROOT / "README.md"
LOCAL_CATALOG = ROOT / "configs" / "model_catalog.local.json"
MARKS = ("<!-- results:{}:start -->", "<!-- results:{}:end -->")  # around each table in the README

SUITES = {
    "toolcall": "Tool calls",
    "agentic": "Agent tasks",
    "reasoning_hard": "Reasoning",
    "grounding": "Grounding",
    "longctx": "Long context",
    "ifeval_local": "Instructions",
    "niah": "Find a fact",
    "determinism": "Same answer twice",
}
TOOL_SUITES = {
    "tool_protocol": "Call format",
    "tool_workflows": "Workflows",
    "tool_reasoning": "Same questions, no tools",
}
WORK_GROUPS = {
    "code_review": "Code review",
    "data_reconciliation": "Data",
    "evidence_assessment": "Evidence",
    "requirements_revision": "Changing requirements",
    "tool_workflows": "Tool workflows",
    "pi_workspace": "Pi projects",
}
CHALLENGE_GROUPS = {
    "aime": "AIME 2025 math",
    "mmlu_pro": "MMLU-Pro",
    "livecodebench_trace": "Code tracing",
    "swe_patch": "One-line repair",
    "automation_sim": "Ledger workflow",
    "terminal_sim": "Server workflow",
}
HARD_GROUPS = {
    "agent": "Repository tasks",
    "code": "State machines",
    "math": "Counting and probability",
    "sem": "Logic and wording",
}
EFFORTS = {"xhigh": "XHigh", "max": "Max", "high": "High", "disabled": "off", "enabled": "on",
           "disabled_requested": "off", "server_default": "server default"}

# speed CSV backend -> (runtime, whether an HTTP server was in the path)
RUNTIMES = {
    "GGUF": ("llama.cpp", False),
    "LLAMACPP_RAW": ("llama.cpp", False),
    "LLAMACPP_API": ("llama.cpp", True),
    "MLX_DIRECT": ("mlx_lm", False),
    "MLX_API": ("mlx_lm", True),
    "MLX_VLM_API": ("mlx_vlm", True),
    "OLLAMA": ("Ollama", True),
}
BACKENDS = {"omlx", "mlx", "llamacpp"}  # label prefixes that name a server, not a publisher
REAL_COUNTS = {"openai_usage", "mlx_native", "llama_bench_native"}
COUNTS_ITSELF = {"GGUF", "LLAMACPP_RAW", "OLLAMA"}  # always real token counts, though early rows don't say so
LONG_REPLY = {"pass_2_normal", "pass_2_long", "pass_2_med"}  # one test under three names
MIN_SPEED_TOKENS = 512
# The first MLX speeds, from the day before the script that logged impossible ones.
FIRST_MLX_DAY = "2026-04-22"

# Written answers that another AI model graded, by session. Not here: sessions stopped early, one on May 2 whose
# replies were cut short by mistake, and one on May 3 where almost no grade could be read.
WRITTEN = {
    "20260424_103015": "April", "20260424_114739": "April", "20260428_153658": "April", "20260430_145240": "April",
    "20260430_185731": "April", "20260502_142516": "May", "20260502_181711": "May", "20260504_181646": "May",
}
WRITTEN_KINDS = {"R": "Reasoning", "C": "Coding", "G": "General"}  # the first letter of a question's name
MAY_QUESTIONS = 22


# -- which builds may be published ------------------------------------------


@dataclass
class Build:
    file: str
    model: str
    build: str
    repos: list[str]
    base: str
    gb: float | None
    aliases: list[str] = field(default_factory=list)
    always_thinks: bool = False
    modified: str = ""  # what a fine-tune or other changed model is
    listed: bool = True
    dates: set[str] = field(default_factory=set)


class Tally(NamedTuple):
    passed: int
    scored: int
    cases: int
    credit: float

    def __str__(self):
        silent = self.cases - self.scored
        return f"{self.passed}/{self.scored}" + (f" ({silent} more gave no answer)" if silent else "")


def bare_name(label: str) -> str:
    return str(label).rstrip("/").split("/")[-1]


def from_listed_repo(name: str, parents: list[str], repos: list[str]) -> bool:
    """Whether the folders in a label fit a listed repository. A bare name or backend prefix has none to check."""
    if not parents or parents[-1] in BACKENDS:
        return True
    if name.endswith(".gguf"):  # owner/repo/file.gguf
        folders = parents[-2:]
        return any(repo.split("/")[-len(folders):] == folders for repo in repos)
    return f"{parents[-1]}/{name}" in repos  # an MLX build is the repository folder itself


class Catalog:
    """Exact lookup. An unknown name returns None unless `everything` is set."""

    def __init__(self, path: Path = BUILDS, everything: bool = False):
        rows = json.loads(Path(path).read_text())["builds"]
        self.builds = [Build(**row) for row in rows]
        self.everything = everything
        self.by_name: dict[str, Build] = {}
        for item in self.builds:
            for name in (item.file, *item.aliases):
                if name in self.by_name:
                    raise ValueError(f"{name} is listed twice")
                self.by_name[name] = item

    def find(self, label: str | None) -> Build | None:
        if not label:
            return None
        name = bare_name(label)
        found = self.by_name.get(name)
        parents = str(label).rstrip("/").split("/")[:-1]
        if found and found.listed and not from_listed_repo(name, parents, found.repos):
            found = None  # the right name from someone else's repository
        if not found and self.everything:
            found = self.by_name[name] = Build(name, name, "not listed", [], "", None, listed=False)
            self.builds.append(found)
        return found

    def find_artifact(self, repo: str, quant: str) -> Build | None:
        for item in self.builds:
            if repo in item.repos and (item.file == bare_name(repo) or item.file.endswith(f"-{quant}.gguf")):
                return item
        return self.find(f"{repo} {quant}") if self.everything else None


def claimed_locally(catalog: Catalog, path: Path = LOCAL_CATALOG) -> list[str]:
    """Listed builds that this machine's own catalog also claims. They stay unpublished unless the list says they're modified."""
    if not path.exists():
        return []
    families = json.loads(path.read_text()).get("model_families", [])
    patterns = [p for f in families for kind in ("gguf_patterns", "mlx_patterns") for p in f.get(kind, [])]
    names = {f"{repo}/{b.file}" for b in catalog.builds if b.listed and not b.modified for repo in b.repos}
    return sorted(name for name in names if any(re.search(p, name, re.IGNORECASE) for p in patterns))


def page_problems(text: str, catalog: Catalog) -> list[str]:
    """Names and links that aren't on the published list."""
    pairs, combined, links = set(), {item.model for item in catalog.builds if item.listed}, set()
    for item in catalog.builds:
        if not item.listed:
            continue
        orgs = [repo.split("/")[0] for repo in item.repos]
        for build in (item.build, *(f"{item.build} ({org})" for org in orgs)):
            pairs.add((item.model, build))
        combined.add(f"{item.model}, {item.build}")
        links.update([*item.repos, item.base])
    problems, header = [], None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            if header[0] == "Part":
                problems += [f"unlisted model: {cell}" for cell in header[2:] if cell not in combined]
            continue
        if set(line) <= set("|-: ") or header[0] != "Model":
            continue
        if len(header) > 1 and header[1] == "Build":
            if (cells[0], cells[1]) not in pairs:
                problems.append(f"unlisted build: {cells[0]} / {cells[1]}")
        elif cells[0] not in combined:
            problems.append(f"unlisted model: {cells[0]}")
    for repo in re.findall(r"huggingface\.co/([\w.-]+/[\w.-]+)", text):
        if repo not in links and not repo.startswith("datasets/"):
            problems.append(f"unlisted link: {repo}")
    for found in re.findall(r"/(?:Users|home)/\w|127\.0\.0\.1|\.private", text):
        problems.append(f"local detail: {found}")
    return problems


# -- reading stored runs -----------------------------------------------------


def run_date(path: Path) -> str:
    """The date in the nearest folder or file name, else when the file was last changed."""
    for part in reversed(path.parts):
        if match := re.search(r"(20\d\d)-?([01]\d)-?([0-3]\d)", part):
            return "-".join(match.groups())
    return date.fromtimestamp(path.stat().st_mtime).isoformat()


def read_lines(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return [row for row in rows if isinstance(row, dict)]


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None


def runtime_of(model: str, software: dict) -> str:
    versions = software.get("runtimes", {})
    if model.startswith("omlx/"):
        name, version = "oMLX", versions.get("oMLX")
    elif model.startswith("llamacpp/"):
        name, version = "llama.cpp", versions.get("llama.cpp (brew)")
    else:
        name, version = "mlx", versions.get("mlx-lm")
    return f"{name} {version}" if version else name


class Store:
    """Everything publishable under one results folder."""

    def __init__(self, root: Path, catalog: Catalog):
        self.catalog = catalog
        self.work, self.challenge, self.hard, self.probes = [], [], [], []
        self.cards, self.speed, self.lengths, self.showdown = [], [], [], []
        self.scores, self.other_versions = [], 0
        self.short = []
        self.first_mlx, self.written = [], []
        self.skipped: dict[str, int] = defaultdict(int)
        seen: set[tuple] = set()
        for folder, dirs, files in os.walk(Path(root).resolve()):
            dirs[:] = sorted(d for d in dirs if d != "transcripts")
            base = Path(folder)
            for name in sorted(files):
                path = base / name
                if name == "manifest.json":
                    self._managed(path)
                elif name == "summary.json":
                    self._summary(path)
                elif name.startswith("quality_") and name.endswith(".json"):
                    self._scorecard(path)
                elif name.startswith("responses_") and name.endswith(".json"):
                    self._written(path)
                elif name.endswith(".jsonl"):
                    self._lines(path)
                elif name.endswith(".csv"):
                    self._speed(path, seen)

    def _build(self, label) -> Build | None:
        found = self.catalog.find(label)
        if label and not found:
            self.skipped[bare_name(label)] += 1
        return found

    def _managed(self, path: Path) -> None:
        manifest = read_json(path)
        if isinstance(manifest, dict) and str(manifest.get("suite", "")).startswith("score-"):
            self._score(path, manifest)
            return
        if isinstance(manifest, dict) and manifest.get("suite") in short_score.SUITES:
            self._short(path, manifest)
            return
        if not isinstance(manifest, dict) or manifest.get("suite") not in ("work-v1", "challenge-v1"):
            return
        for run in manifest["runs"]:
            build = self._build(run["model"])
            file = path.parent / run["path"]
            rows = read_lines(file) if file.exists() else []
            if not build or not rows:
                continue
            is_work = manifest["suite"] == "work-v1"
            rows = [work_report.regrade(row) if is_work else work_report.challenge_review(row) for row in rows]
            (self.work if is_work else self.challenge).append(dict(
                build=build, date=run_date(path), rows=rows, seed=manifest["seed"],
                planned=manifest["tasks"], effort=run.get("effort"),
                runtime=runtime_of(run["model"], manifest.get("software", {})),
                stats=work_report.summarize(rows),
                complete=run["status"] == "complete" and len(rows) == manifest["tasks"],
            ))

    def _score(self, path: Path, manifest: dict) -> None:
        """Only runs of the current version's exact tasks and grading. The score is worked out again here."""
        if manifest.get("quick"):
            return
        if manifest["tasks_sha256"] != hearth_score.tasks_sha() or manifest["graders_sha256"] not in hearth_score.GRADERS:
            self.other_versions += 1
            return
        file = path.parent / manifest["path"]
        rows = read_lines(file) if file.exists() else []
        if rows and (build := self._build(manifest["model"])):
            self.scores.append(dict(build=build, date=run_date(path), when=manifest["sessions"][0]["started"],
                                    effort=manifest["effort"], runtime=manifest["runtime"],
                                    context=manifest["context"],
                                    speed=manifest.get("speed", {}), **hearth_score.summarize(rows)))

    def _short(self, path: Path, manifest: dict) -> None:
        """A version 2 run, graded again under today's rules. A level with no finished round is left out."""
        rows = [short_score.regrade(row) for file in sorted(path.parent.glob("run-*.jsonl")) for row in read_lines(file)]
        if not rows or not (build := self._build(manifest["model"])):
            return
        if manifest["fingerprint"] not in short_score.FINGERPRINTS:
            self.other_versions += 1
            return
        by_level = {level: [r for r in rows if r["level"] == level] for level in manifest["levels"]}
        levels = {level: short_score.summarize(mine) for level, mine in by_level.items()}
        levels = {level: result for level, result in levels.items() if result["rounds"]}
        if levels:
            self.short.append(dict(build=build, date=max(row["at"] for row in rows)[:10], runtime=manifest["runtime"],
                                   when=manifest["sessions"][0]["started"], fingerprint=manifest["fingerprint"],
                                   rows=by_level, levels=levels, planned=manifest["rounds"],
                                   complete=all(levels.get(level, {}).get("rounds") == manifest["rounds"]
                                                for level in manifest["levels"])))

    def _summary(self, path: Path) -> None:
        data = read_json(path)
        if isinstance(data, dict) and data.get("mode") == "core" and "arms" in data:
            for arm in data["arms"]:
                artifact = arm["artifact"]
                build = self.catalog.find_artifact(artifact["repo"], artifact["quant_label"])
                if build and arm["status"] in ("complete", "partial"):
                    self.showdown.append(dict(build=build, date=data["generated_at"][:10], arm=arm,
                                              org=artifact["repo"].split("/")[0]))
        elif isinstance(data, list) and data and "target_input" in data[0]:
            manifest = read_json(path.with_name("manifest.json")) or {}
            build = self._build(manifest.get("model"))
            if not build:
                return
            cells = {row["target_input"]: (row["output_tokens_per_second"], row["time_to_first_answer_s"])
                     for row in data if row["cache"] == "fresh" and row["valid"]}
            self._add_length(build, run_date(path), "oMLX" if manifest["backend"] == "omlx" else "llama.cpp",
                             "off" if manifest.get("no_thinking") else "on", cells)

    def _add_length(self, build, day, runtime, thinking, cells) -> None:
        by_size = {round(size / 1000): value for size, value in cells.items()}
        if by_size:
            self.lengths.append(dict(build=build, date=day, runtime=runtime, thinking=thinking, cells=by_size))

    def _scorecard(self, path: Path) -> None:
        data = read_json(path)
        # Showdown arms are read from that study's own summary.
        if not isinstance(data, dict) or "evals" not in data or (path.parent.parent / "result.json").exists():
            return
        build = self._build(data["model"])
        if not build:
            return
        evals = {}
        for item in data["evals"]:
            scored = item.get("scored", item["cases"])
            if item.get("mean_score") is not None and scored:
                evals[item["eval"]] = Tally(round(item["strict_pass_rate"] * scored), scored, item["cases"],
                                            item["mean_score"])
        backend = data["backend"].lower().replace(".", "")
        runtime = ("llama.cpp" if "llama" in backend else "oMLX" if "omlx" in backend
                   else "mlx_vlm" if "vlm" in backend else "mlx_lm")
        thinking = data.get("reasoning_effort") or data.get("thinking")
        self.cards.append(dict(build=build, date=data["generated_at"][:10], when=data["generated_at"],
                               evals=evals, runtime=runtime, effort=thinking))

    def _lines(self, path: Path) -> None:
        with path.open(errors="replace") as handle:
            head = handle.readline()
        try:
            first = json.loads(head)
        except ValueError:
            return
        if not isinstance(first, dict):
            return
        if {"case", "alias", "effort"} <= first.keys():
            target = self.probes
        elif {"id", "passed", "format", "effort", "turns"} <= first.keys():
            target = self.hard
        elif first.get("profile_id") == "local_practical":
            self._profile(path)
            return
        else:
            return
        rows = read_lines(path)
        build = self._build(self._probe_model(first))
        if build:
            target.append(dict(build=build, date=run_date(path), rows=rows, effort=first["effort"]))

    @staticmethod
    def _probe_model(row: dict) -> str:
        return row["model"]

    def _profile(self, path: Path) -> None:
        rows = [r for r in read_lines(path) if r.get("concurrency") == 1 and r["cache_state"] == "cold"
                and r["status"] == "ok"]
        if not rows or not (build := self._build(rows[0]["model"])):
            return
        cells = {}
        for size in {r["target_input_tokens"] for r in rows}:
            same = [r for r in rows if r["target_input_tokens"] == size]
            cells[size] = (statistics.median(r["output_tokens_per_second"] for r in same),
                           statistics.median(r["time_to_first_token_s"] for r in same))
        queue = read_json(path.parent.parent / "queue.json") or {}
        backend = next((job.get("backend") for job in queue.get("jobs", [])
                        if bare_name(job.get("model", "")) == bare_name(rows[0]["model"])), None)
        runtime = "llama.cpp" if build.file.endswith(".gguf") else "oMLX" if backend == "omlx" else "not recorded"
        self._add_length(build, run_date(path), runtime, rows[0].get("thinking"), cells)

    def _speed(self, path: Path, seen: set) -> None:
        with path.open(errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"run_id", "pass_name", "gen_tps", "backend"} <= set(reader.fieldnames or ()):
                return
            for row in reader:
                key = tuple(row.get(k) for k in ("timestamp", "run_id", "model_name", "backend", "pass_name"))
                first = is_first_mlx(row)
                if key in seen or not (first or usable_speed(row)):
                    continue
                seen.add(key)
                if not (build := self._build(row["model_name"])):
                    continue
                if first:
                    self.first_mlx.append(dict(build=build, date=row["timestamp"][:10], tps=float(row["gen_tps"])))
                    continue
                runtime, served = RUNTIMES[row["backend"]]
                self.speed.append(dict(build=build, date=row["timestamp"][:10], runtime=runtime, served=served,
                                       tps=float(row["gen_tps"]), ttft=float(row.get("ttft_s") or 0),
                                       reading=float(row.get("prompt_tps") or 0) if runtime == "llama.cpp" and not served else 0))

    def _written(self, path: Path) -> None:
        """Grades out of 100 for one session. An answer that never arrived or a grade that couldn't be read is left out."""
        stamp = path.stem.removeprefix("responses_")
        if stamp not in WRITTEN:
            return
        data = read_json(path)
        arrived = {(r["model_key"], r["prompt_id"]) for r in data["responses"] if len(r["response"].strip()) >= 100}
        by_model = defaultdict(dict)
        for grade in data["judgements"]:
            if (grade["model_key"], grade["prompt_id"]) in arrived and not grade["verdict"].startswith("[parse error"):
                by_model[grade["model_key"]][grade["prompt_id"]] = (
                    grade["correctness"] + grade["depth"] + grade["clarity"]) / 0.3
        for name, grades in by_model.items():
            if build := self._build(name):
                self.written.append(dict(build=build, date=run_date(path), month=WRITTEN[stamp], grades=grades))


def is_first_mlx(row: dict) -> bool:
    """April 22's MLX rows with replies of about 1,000 tokens. They kept the speed but not the token count."""
    return (row.get("backend") == "MLX" and row["timestamp"][:10] == FIRST_MLX_DAY and row.get("status") == "ok"
            and row.get("pass_name") in ("pass_2_long", "pass_3_best_prac"))


def usable_speed(row: dict) -> bool:
    """A plain single-request run with a real token count."""
    backend = row.get("backend")
    if backend not in RUNTIMES or row.get("pass_name") not in LONG_REPLY:
        return False
    if row.get("status") != "ok" or row.get("mtp") not in (None, "", "off"):
        return False
    if row.get("concurrency") not in (None, "", "1"):
        return False
    if row.get("token_count_method") not in REAL_COUNTS and backend not in COUNTS_ITSELF:
        return False
    # In May 2026 every GGUF read about 58 tok/s through the server, from a 4 GB
    # model to a 25 GB one, while the engine measured 10 to 109. The server was
    # probably still running one model, so none of those rows can be trusted.
    if backend == "LLAMACPP_API" and row["timestamp"] < "2026-06":
        return False
    return float(row["gen_tps"] or 0) > 0 and float(row.get("gen_tokens") or 0) >= MIN_SPEED_TOKENS


# -- formatting --------------------------------------------------------------


def table(headers: list[str], rows: list[list], left: int = 2) -> list[str]:
    marks = ["---" if i < left else "---:" for i in range(len(headers))]
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(marks) + "|",
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)]


def names(build: Build, day: str | None = None) -> list[str]:
    if day:
        build.dates.add(day)
    return [build.model, build.build]


def day_text(value: str) -> str:
    day = date.fromisoformat(value)
    return f"{day:%b} {day.day}, {day.year}"


def span(days: list[str]) -> str:
    first, last = day_text(min(days)), day_text(max(days))
    return first if first == last else f"{first} to {last}"


def effort_text(value: str | None, build: Build) -> str:
    if build.always_thinks and value in (None, "disabled", "enabled", "disabled_requested"):
        return "always on"
    return EFFORTS.get(value, value) if value else "not recorded"


def minutes(seconds: float) -> str:
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


def newest(runs: list[dict], key) -> list[dict]:
    """The latest run for each key."""
    latest = {}
    for run in sorted(runs, key=lambda r: r.get("when", r["date"])):
        latest[key(run)] = run
    return list(latest.values())


# -- the score ---------------------------------------------------------------


def best_known(store: Store) -> list[dict]:
    """The latest finished score per build, runtime and setting, or the latest attempt if none finished."""
    def key(run):
        return run["build"].file, run["runtime"], run["effort"]
    done = newest([r for r in store.scores if r["complete"]], key)
    have = {key(run) for run in done}
    started = newest([r for r in store.scores if key(r) not in have], key)
    return sorted(done, key=lambda r: -r["score"]) + sorted(started, key=lambda r: -r["finished"])


def score_text(run: dict) -> str:
    if not run["complete"]:
        return f"partial ({run['finished']}/{run['planned']})"
    return f"{run['score']:.0f} ± {run['margin']:.0f}"


def score_glance(store: Store) -> list[str]:
    """Finished scores, best first."""
    rows = []
    for run in (r for r in best_known(store) if r["complete"]):
        rate = run["speed"].get("output_tokens_per_second")
        run["build"].dates.add(run["date"])
        rows.append([f"{run['build'].model}, {run['build'].build}", f"**{score_text(run)}**",
                     *(f"{run['groups'][group]:.0%}" for group in hearth_score.GROUPS),
                     f"{rate:.0f}" if rate else "—", duration(run["seconds"]), day_text(run["date"])])
    if not rows:
        return ["No model has finished a score run yet."]
    return table(["Model", "Score", *hearth_score.GROUPS.values(), "Output tok/s", "Full run", "Tested"], rows, 1)


def duration(seconds: float) -> str:
    whole = round(seconds / 60)
    return f"{whole // 60} h {whole % 60:02d} min" if whole >= 60 else f"{whole} min"


def score_section(store: Store) -> list[str]:
    weights = {group: sum(p.weight for p in hearth_score.PARTS if p.group == group) for group in hearth_score.GROUPS}
    total = sum(part.tasks for part in hearth_score.PARTS)
    lines = [
        f"## Hearthbench score {hearth_score.VERSION}", "", *score_glance(store), "",
        f"100 means full marks on {total} fixed tasks: "
        + ", ".join(f"{title.lower()} {weights[group]:g}%" for group, title in hearth_score.GROUPS.items())
        + ". The ± is a rough 95% range that comes from having so few tasks, so treat scores whose ranges overlap as a "
          "tie. Speed doesn't count towards the score. [How it works](SCORE.md).",
    ]
    runs = best_known(store)
    if not runs:
        return lines
    rows = []
    for run in runs:
        speed = run["speed"]
        rate, first = speed.get("output_tokens_per_second"), speed.get("time_to_first_token_s")
        rows.append([*names(run["build"], run["date"]), run["runtime"], effort_text(run["effort"], run["build"]),
                     f"{run['context'] // 1024}K", day_text(run["date"]), score_text(run), run["cut_off"], run["refused"], run["format_misses"],
                     f"{run['median_s']:.1f} s" if run["median_s"] else "—", f"{run['generated']:,}",
                     f"{rate:.1f}" if rate else "—", f"{first:.2f} s" if first else "—"])
    lines += ["", "How each run went. A reply cut off by the 32,768-token limit counts as wrong, and so does a request the "
              "server refuses twice. \"Wrong format\" counts right answers that kept their credit despite missing the "
              "requested format.", "",
              *table(["Model", "Build", "Runtime", "Thinking", "Context", "Tested", "Score", "Cut off", "Refused", "Wrong format",
                      "Median task", "Tokens written", "Output tok/s", "First token"], rows, 6)]
    rows = []
    for part in hearth_score.PARTS:
        cells = []
        for run in runs:
            item = run["parts"][part.name]
            cells.append("—" if not item["done"] else f"{item['share']:.0%}" if part.name == "work"
                         else f"{item['credit']:g}/{item['graded']}")
        rows.append([part.title, f"{part.weight:g}", *cells])
    lines += ["", "Every part, with its weight:", "",
              *table(["Part", "Weight", *(f"{r['build'].model}, {r['build'].build}" for r in runs)], rows, 1)]
    return lines


# -- version 2 ---------------------------------------------------------------

LEVELS = {"off": "Off", "low": "Low", "medium": "Medium", "high": "High", "xhigh": "XHigh", "on": "On"}


def short_runs(store: Store) -> list[dict]:
    """The latest version 2 run per build, best level first."""
    latest = newest(store.short, lambda r: (r["build"].file, r["runtime"]))
    for run in latest:
        run["build"].dates.add(run["date"])
    return sorted(latest, key=lambda r: -max(level["score"] for level in r["levels"].values()))


def short_score_text(result: dict, planned: int) -> str:
    if result["rounds"] < planned:
        return f"{result['score']:.0f} so far, {result['rounds']} of {planned} rounds"
    return f"{result['score']:.0f} ± {result['margin']:.0f}"


def short_glance(store: Store) -> list[str]:
    """One row per model with every thinking level side by side."""
    runs = short_runs(store)
    if not runs:
        return ["No model has finished a round of version 2 yet."]
    shown = [level for level in LEVELS if any(level in run["levels"] for run in runs)]
    rows = []
    for run in runs:
        top = max(result["score"] for result in run["levels"].values())
        cells = []
        for level in shown:
            result = run["levels"].get(level)
            text = short_score_text(result, run["planned"]) if result else "—"
            cells.append(f"**{text}**" if run["complete"] and result and result["score"] == top else text)
        rows.append([f"{run['build'].model}, {run['build'].build}", *cells, day_text(run["date"])])
    return table(["Model", *(f"Thinking {LEVELS[level].lower()}" for level in shown), "Tested"], rows, 1)


def short_section(store: Store) -> list[str]:
    runs = short_runs(store)
    if not runs:
        return []
    lines = [
        f"## Hearthbench score {short_score.VERSION}", "", *short_glance(store), "",
        f"Twelve kinds of question, asked {short_score.ROUNDS} times each with new numbers, at every thinking level a model "
        "has. Every kind is worth the same, and partly right answers earn part of the points. A model's best level is in "
        "bold. The ± is a rough 95% range, so treat levels whose ranges overlap as a tie. "
        "**Don't compare these with version 1 scores.** It's a different and harder test.", "",
        "How each level went. Time and tokens cover all the questions at that level. A reply cut off by the "
        f"{short_score.REPLY_TOKENS:,}-token limit gets no points.", ""]
    rows, kinds = [], []
    for run in runs:
        for level, result in run["levels"].items():
            lead = [*names(run["build"], run["date"]), LEVELS[level]]
            rows.append([*lead, run["runtime"], short_score_text(result, run["planned"]),
                         *(f"{share:.0%}" for share in result["groups"].values()), result["cut_off"],
                         f"{result['generated']:,}", duration(result["seconds"])])
            kinds.append([*lead, *(f"{result['kinds'][kind]:.0%}" for kind in short_score.KINDS)])
    return [*lines, *table(["Model", "Build", "Thinking", "Runtime", "Score", *short_score.GROUPS, "Cut off",
                            "Tokens written", "Time"], rows, 4),
            "", "Points earned on each kind of question:", "",
            *table(["Model", "Build", "Thinking", *short_score.KINDS.values()], kinds, 3)]


# -- everything before the score ---------------------------------------------


def older(store: Store) -> list[dict]:
    """What each build did before the score existed, in the same units: percent right and tokens a second."""
    found: dict[str, dict] = {}

    def note(build: Build, day: str, name: str, value, first: bool = False) -> None:
        entry = found.setdefault(build.file, dict(build=build, dates=set(), speeds=[]))
        entry["dates"].add(day)
        if name == "speed":
            entry["speeds"].append((day, *value))
        elif name not in entry or day >= entry[name][0]:
            entry[name] = (day, value)

    for card in store.cards:
        done = [card["evals"][suite].credit for suite in SUITES if suite in card["evals"]]
        if len(done) >= 6:  # one or two easy suites would flatter a model
            note(card["build"], card["date"], "small", statistics.mean(done))
    for item in store.showdown:
        done = [value for suite in SUITES if (value := item["arm"]["axes"].get(suite)) is not None]
        if len(done) >= 6:
            note(item["build"], item["date"], "small", statistics.mean(done))
        for probe in item["arm"].get("throughput", ()):
            if probe["probe"] == "short" and probe["status"] == "ok":
                note(item["build"], item["date"], "speed", (True, probe["gen_tps"]))
    for run in filter(scored, store.work):
        note(run["build"], run["date"], "work", run["stats"]["macro"])
    for run in store.hard:
        note(run["build"], run["date"], "hard", statistics.mean(r["passed"] is True for r in run["rows"]))
    totals = challenge_totals(store)
    for run in store.challenge:
        quiz = totals[run["build"].file]
        note(run["build"], run["date"], "challenge", quiz["right"] / quiz["asked"])
    for row in store.speed:
        if row["runtime"] != "Ollama":  # the same files run at other speeds there
            note(row["build"], row["date"], "speed", (row["served"], row["tps"]))
    for item in store.lengths:
        if 1 in item["cells"]:
            note(item["build"], item["date"], "speed", (True, item["cells"][1][0]))
    for item in stream_rows(store):
        if item["size"] == 1024:
            note(item["build"], item["date"], "speed", (True, item["row"]["output_tokens_per_second"]))
    for entry in found.values():
        served = any(row[1] for row in entry["speeds"])
        same = [row for row in entry["speeds"] if row[1] == served]
        last = max((day for day, *_ in same), default=None)
        entry["served"] = served
        entry["tps"] = statistics.median(tps for day, _, tps in same if day == last) if same else None
    return list(found.values())


def lineup(store: Store) -> list[dict]:
    """Every build with both scores, version 1's parts, and speed. Most builds only have a speed."""
    found = {entry["build"].file: dict(build=entry["build"], days=set(entry["dates"]), v1=None, v2=None, kinds={},
                                       tps=entry["tps"], served=entry["served"]) for entry in older(store)}

    def entry_for(run: dict) -> dict:
        blank = dict(build=run["build"], days=set(), v1=None, v2=None, kinds={}, tps=None, served=True)
        entry = found.setdefault(run["build"].file, blank)
        entry["days"].add(run["date"])
        return entry

    for run in reversed([run for run in best_known(store) if run["complete"]]):  # the best one is written last
        entry_for(run).update(v1=run["score"], kinds=run["groups"])
        if rate := run["speed"].get("output_tokens_per_second"):
            found[run["build"].file].update(tps=rate, served=True)
    for run in short_runs(store):
        if run["complete"]:
            entry_for(run)["v2"] = max(level["score"] for level in run["levels"].values())
    return list(found.values())


# Short, so the README table fits GitHub's column. The groups are in version 1's order.
LINEUP = ["V2", "V1", "Everyday", "Hard", "Tools", "Challenge", "Basics", "Tok/s", "GB"]


def size_text(build: Build) -> str:
    return f"{build.gb:.0f}" if build.gb else ""


def scores_table(store: Store) -> list[str]:
    """Builds with a finished score, best first."""
    rows = []
    for entry in sorted(lineup(store), key=lambda e: (e["v2"] or -1, e["v1"] or -1), reverse=True):
        if entry["v1"] is None and entry["v2"] is None:
            continue
        entry["build"].dates |= entry["days"]
        rows.append([entry["build"].model,
                     *(f"**{entry[version]:.0f}**" if entry[version] is not None else "" for version in ("v2", "v1")),
                     *(f"{entry['kinds'][name]:.0%}" if name in entry["kinds"] else "" for name in hearth_score.GROUPS),
                     f"{entry['tps']:.0f}" if entry["tps"] else "", size_text(entry["build"])])
    if not rows:
        return ["No model has finished a score yet."]
    return table(["Model", *LINEUP], rows, 1)


def earlier_table(store: Store) -> list[str]:
    """Version 1's kinds of test, run before it existed. The September study has its own table."""
    studied, rows = {item["build"].file for item in store.showdown}, []
    kinds = ("work", "hard", "challenge", "small")
    for entry in older(store):
        have = [name for name in kinds if name in entry]
        if not have or (have == ["small"] and entry["build"].file in studied):
            continue
        rows.append((len(have), statistics.mean(entry[name][1] for name in have), [
            *names(entry["build"]), *(f"{entry[name][1]:.0%}" if name in entry else "" for name in kinds)]))
    if not rows:
        return ["No earlier runs."]
    rows.sort(key=lambda row: row[:2], reverse=True)
    return table(["Model", "Build", "Everyday", "Hard", "Challenge", "Small"], [row[2] for row in rows])


# -- written answers graded by another model ----------------------------------


def by_build(runs: list[dict]) -> list[tuple[Build, list[dict]]]:
    groups = defaultdict(list)
    for run in runs:
        run["build"].dates.add(run["date"])
        groups[run["build"].file].append(run)
    return sorted(((mine[0]["build"], mine) for mine in groups.values()), key=lambda g: (g[0].model, g[0].gb or 0))


def april_table(store: Store, detail: bool = False) -> list[str]:
    """The lowest and highest run of each build, because repeat runs were far apart."""
    rows = []
    for build, runs in by_build([run for run in store.written if run["month"] == "April"]):
        scores = [statistics.mean(run["grades"].values()) for run in runs]
        kinds = [[value for run in runs for name, value in run["grades"].items() if name[0] == letter]
                 for letter in (WRITTEN_KINDS if detail else ())]
        rows.append([build.model, build.build, f"{min(scores):.0f}", f"{max(scores):.0f}", len(runs),
                     *(f"{statistics.mean(values):.0f}" if values else "" for values in kinds)])
    if not rows:
        return ["No graded sessions."]
    return table(["Model", "Build", "Lowest run", "Highest run", "Runs", *(WRITTEN_KINDS.values() if detail else ())], rows)


def may_scores(store: Store) -> list[tuple[Build, float, int]]:
    """A score per build, allowing for which questions it happened to have graded.

    Many grades couldn't be read, so builds were graded on different questions. Each one is compared with the average
    for the questions it did have, and that gap is added to the average over all questions.
    """
    answers = {}
    for build, runs in by_build([run for run in store.written if run["month"] == "May"]):
        grades = defaultdict(list)
        for run in runs:
            for name, value in run["grades"].items():
                grades[name].append(value)
        answers[build.file] = build, {name: statistics.mean(values) for name, values in grades.items()}
    usual = {name: statistics.mean(mine[name] for _, mine in answers.values() if name in mine)
             for name in {name for _, mine in answers.values() for name in mine}}
    found = [(build, statistics.mean(usual.values()) + statistics.mean(value - usual[name] for name, value in mine.items()),
              len(mine)) for build, mine in answers.values()]
    return sorted(found, key=lambda row: -row[1])


def may_table(store: Store) -> list[str]:
    rows = [[build.model, build.build, f"{score:.0f}", f"{count} of {MAY_QUESTIONS}"]
            for build, score, count in may_scores(store)]
    return table(["Model", "Build", "Score", "Questions graded"], rows) if rows else ["No graded sessions."]


def written_section(store: Store) -> list[str]:
    if not store.written:
        return []
    return ["## Written answers graded by another AI", "",
            "From April and May 2026, before I had tests that code could grade. Another model marked each answer out of 10 "
            "for correctness, depth and clarity, shown here out of 100. These aren't version 1 or version 2 scores and "
            "can't be turned into them, because no model has done both.", "",
            "### April", "",
            "Thirteen questions: five reasoning, five coding and three general. Replies stopped at 600 tokens, so most were "
            "cut off. About seven in ten Qwen3.6 replies, and some from Qwen3.5 9B, were still reasoning at that point, so "
            "the judge mostly marked Qwen3.6's notes and not its answers. The judge was Qwen3.6 35B A3B itself, and it gave "
            "its own build anywhere from 56 to 89, so don't rank models by this. Three of the runs "
            "went through Ollama with the same files. The last three columns average every run.", "", *april_table(store, detail=True), "",
            "### May", "",
            "The same questions and nine more, with full-length replies and thinking off. The judge was DeepSeek V4 Pro. "
            "Many of its grades couldn't be read, so each score allows for which questions that build had graded. "
            "Treat gaps of less than ten points as ties.", "", *may_table(store)]


# -- everyday work -----------------------------------------------------------


def fixture_map(run: dict) -> dict:
    return {(r["trial"], r["id"]): r.get("fixture_sha256") or "old:" + sha256(r["prompt"].encode()).hexdigest()
            for r in run["rows"]}


def work_sets(runs: list[dict]) -> list[list[dict]]:
    """Group runs that answered identical tasks. A cut-short run joins the set it belongs to."""
    sets: list[tuple[dict, list[dict]]] = []
    for run in sorted(runs, key=lambda r: -len(r["rows"])):
        tasks = fixture_map(run)
        for known, members in sets:
            if tasks.items() <= known.items():
                members.append(run)
                break
        else:
            sets.append((tasks, [run]))
    return sorted((members for _, members in sets), key=lambda m: max(r["date"] for r in m), reverse=True)


def scored(run: dict) -> bool:
    return run["complete"] and run["stats"]["scored"] == run["planned"]


def featured(runs: list[dict]) -> list[dict]:
    """Latest finished run per build, from the set of identical tasks that most builds have done."""
    best: list[dict] = []
    for members in work_sets(runs):
        latest = newest([r for r in members if scored(r)], lambda r: r["build"].file)
        if len(latest) > len(best):
            best = latest
    return sorted(best, key=lambda r: -r["stats"]["macro"])


def work_section(store: Store) -> list[str]:
    lines = [
        "## Everyday work", "",
        "Fifteen tasks in six equally weighted groups: code review, reconciling data, judging evidence, changing "
        "requirements, tool workflows and small projects run through the Pi coding agent. The score is the share of "
        "named checks passed. \"All checks\" counts tasks with nothing missed, including the requested format. "
        "[How it works](BENCHMARKS.md#everyday-work).",
    ]
    sets = work_sets(store.work)
    top = featured(store.work)
    for members in sets:
        seed = members[0]["seed"]
        old = any(value.startswith("old:") for value in fixture_map(members[0]).values())
        lines += ["", f"### {span([r['date'] for r in members])}, seed {seed}"
                  + (", earlier version of the tasks" if old else ""), ""]
        rows = []
        for run in sorted(members, key=lambda r: (not scored(r), r["date"], -(r["stats"]["macro"] or 0))):
            stats = run["stats"]
            done = scored(run)
            rows.append([*names(run["build"], run["date"]), run["runtime"], effort_text(run["effort"], run["build"]),
                         day_text(run["date"]), f"{stats['scored']}/{run['planned']}",
                         f"{stats['macro']:.1%}" if done else "partial",
                         f"{stats['strict']}/{stats['scored']}" if done else "—",
                         f"{stats['median_s']:.1f} s" if done else "—", minutes(stats["total_s"]) if done else "—"])
        lines += table(["Model", "Build", "Runtime", "Thinking", "Tested", "Finished", "Score", "All checks",
                        "Median task", "Total time"], rows, 5)
        if top and top[0] in members:
            lines += ["", "By group, using each build's latest run. The last column is the gap to the top score with a "
                      "95% range from resampling the tasks. A range that includes zero means the gap could be chance.", ""]
            rows = []
            for run in top:
                gap = "—"
                if run is not top[0]:
                    stats = work_report.delta(work_report.paired([top[0]["rows"], run["rows"]]), seed)
                    gap = (f"{0 - 100 * stats['difference']:+.1f} ({0 - 100 * stats['high']:+.1f} "
                           f"to {0 - 100 * stats['low']:+.1f})")
                rows.append([*names(run["build"]), *(f"{run['stats']['categories'][g]:.0%}" for g in WORK_GROUPS), gap])
            lines += table(["Model", "Build", *WORK_GROUPS.values(), "Gap in points"], rows)
    lines += ["", "The grader looks for specific statements in prose, so it can miss a correct answer that is worded "
              "differently. This page grades the saved answers again with the current checks, so a score here can differ "
              "from the one printed when the run finished."]
    if any(run["date"] == "2026-12-11" for run in store.work):
        lines[-1] += (" I corrected the checks on December 23, after finding they had failed many right answers. As a "
                      "test, I compared them with a review of the December 11 answers that another AI model did at the "
                      "time. The old checks agreed with it on 108 of 136 verdicts and the corrected ones on 134.")
    return lines


# -- harder questions --------------------------------------------------------


def challenge_totals(store: Store) -> dict[str, dict]:
    totals: dict[str, dict] = {}
    for run in sorted(store.challenge, key=lambda r: r["date"]):
        entry = totals.setdefault(run["build"].file, dict(build=run["build"], rows={}, runs=[]))
        entry["runs"].append(run)
        for row in run["rows"]:
            entry["rows"][(row["seed"], row["category"])] = row
    for entry in totals.values():
        rows = list(entry["rows"].values())
        entry.update(asked=sum(r["status"] in ("ok", "truncated") for r in rows), right=sum(r["score"] == 1 for r in rows), exact=sum(bool(r["strict"]) for r in rows),
                     cut=sum(r["status"] == "truncated" for r in rows),
                     failed=sum(r["status"] not in ("ok", "truncated") for r in rows))
    return totals


def right_of(rows: list[dict], empty: str = "—") -> str:
    """Right answers over questions that got a reply. A cut-off reply counts, a failed request doesn't."""
    asked = [r for r in rows if r["status"] in ("ok", "truncated")]
    return f"{sum(r['score'] == 1 for r in asked)}/{len(asked)}" if asked else empty


def challenge_section(store: Store) -> list[str]:
    totals = sorted(challenge_totals(store).values(), key=lambda e: (-e["asked"], -e["right"]))
    if not totals:
        return []
    seeds = sorted({seed for entry in totals for seed, _ in entry["rows"]})
    lines = [
        "## Challenge questions", "",
        "Each round asks one public question or simulated workflow from six categories. \"Right\" accepts a correct "
        "answer inside a single Markdown wrapper. For the two workflows it means every required step and value was "
        "right, whatever text surrounds them. \"Exact\" also needs the format the question asked for. A reply cut "
        "off by the token limit counts as not right. A request that failed isn't counted. [Sources and rules](BENCHMARKS.md#challenge-samples).", "",
    ]
    rows = []
    for entry in totals:
        run = entry["runs"][-1]
        cells = []
        for seed in seeds:
            cells.append(right_of([r for (s, _), r in entry["rows"].items() if s == seed], "not run"))
        rows.append([*names(entry["build"], run["date"]), run["runtime"], effort_text(run["effort"], entry["build"]),
                     day_text(run["date"]), *cells, f"{entry['right']}/{entry['asked']}",
                     f"{entry['exact']}/{entry['asked']}", entry["cut"], entry["failed"]])
    lines += table(["Model", "Build", "Runtime", "Thinking", "Tested", *(f"Round {s + 1}" for s in seeds), "Right",
                    "Exact", "Cut off", "Request failed"], rows, 5)
    lines += ["", "Right answers by category:", ""]
    rows = []
    for entry in totals:
        cells = []
        for group in CHALLENGE_GROUPS:
            cells.append(right_of([r for (_, g), r in entry["rows"].items() if g == group]))
        rows.append([*names(entry["build"]), *cells])
    lines += table(["Model", "Build", *CHALLENGE_GROUPS.values()], rows)
    lines += ["", "These are small samples of public sets, not official leaderboard scores. Compare totals only "
              "between builds that did the same rounds."]
    return lines


def hard_counts(run: dict) -> dict[str, tuple[int, int]]:
    groups = {}
    for group in HARD_GROUPS:
        rows = [r for r in run["rows"] if r["id"].startswith(group + "_")]
        groups[group] = (sum(r["passed"] is True for r in rows), len(rows))
    return groups


def hard_section(store: Store) -> list[str]:
    runs = sorted(newest(store.hard, lambda r: r["build"].file),
                  key=lambda r: -sum(row["passed"] is True for row in r["rows"]))
    if not runs:
        return []
    rows = []
    for run in runs:
        items = run["rows"]
        rows.append([*names(run["build"], run["date"]), effort_text(run["effort"], run["build"]), day_text(run["date"]),
                     f"{sum(r['passed'] is True for r in items)}/{len(items)}",
                     *(f"{a}/{b}" for a, b in hard_counts(run).values()),
                     sum(r["error"] == "truncated" for r in items),
                     f"{statistics.median(r['seconds'] for r in items):.0f} s", minutes(sum(r["seconds"] for r in items))])
    lines = ["## Hard problems", "",
             "One pass over 15 problems with checkable answers: four agent tasks in a simulated repository, three "
             "finite state machines, four counting or probability questions and four logic puzzles. The puzzles were "
             "written for this set and their answers were worked out by enumeration. The same 15 are now part of the "
             "[Hearthbench score](SCORE.md).", ""]
    lines += table(["Model", "Build", "Thinking", "Tested", "Solved", *HARD_GROUPS.values(), "Cut off", "Median task",
                    "Total time"], rows, 4)
    if any(run["date"] == "2026-12-19" for run in runs):
        lines += ["", "These are the automatic grades. Rereading the December 19 answers turned up two slips. One Muse "
                  "answer marked wrong was right, and one Qwen4 answer marked right had ignored the requested format."]
    return lines


# -- focused checks ----------------------------------------------------------


def probes_section(store: Store) -> list[str]:
    runs = newest(store.probes, lambda r: r["build"].file)
    rows = []
    for run in runs:
        cells = []
        for suite in SUITES:
            got = [r for r in run["rows"] if r.get("suite") == suite]
            if suite == "determinism":
                answers = [r["answer"] for r in got if not r["error"]]
                cells.append("—" if len(answers) < 2 else "yes" if len(set(answers)) == 1 else "no")
            else:
                got = [r for r in got if not r["error"]]
                cells.append(f"{sum(r['passed'] is True for r in got)}/{len(got)}" if got else "—")
        rows.append([*names(run["build"], run["date"]), effort_text(run["effort"], run["build"]),
                     day_text(run["date"]), *cells])
    if not rows:
        return []
    return ["### Quick check at full reasoning", "",
            "A sample of each suite with thinking at its highest setting. The long prompts were about 31,000 tokens. "
            "A request that failed isn't counted.", "",
            *table(["Model", "Build", "Thinking", "Tested", *SUITES.values()], sorted(rows), 4)]


def card_cells(evals: dict, suites: dict, credit: bool = False) -> list[str]:
    return [str(evals[s]) + (f" ({evals[s].credit:.0%})" if credit else "") if s in evals else "—" for s in suites]


def cards_section(store: Store) -> list[str]:
    full, tools, small = [], [], []
    for card in store.cards:
        have = card["evals"]
        if sum(s in have for s in SUITES) >= 6:
            full.append(card)
        elif any(s in have for s in TOOL_SUITES):
            # One-case spot checks and parser experiments aren't comparable with a full run.
            if all(s in have and have[s].cases >= 5 for s in TOOL_SUITES):
                tools.append(card)
        elif have:
            small.append(card)
    lines = []

    def key(card):
        return card["build"].file, card["runtime"], card["effort"]

    def lead(card):
        return [*names(card["build"], card["date"]), card["runtime"], effort_text(card["effort"], card["build"]),
                day_text(card["date"])]

    heads = ["Model", "Build", "Runtime", "Thinking", "Tested"]
    if full:
        latest = newest(full, key)
        rows = [[*lead(c), *card_cells(c["evals"], SUITES)] for c in latest]
        sizes = [{c["evals"][s].cases for c in latest if s in c["evals"]} for s in SUITES]
        same = " Every row had the same number of cases." if all(len(size) <= 1 for size in sizes) else ""
        lines += ["", "### Full suite", "", f"Cases passed outright, with no partial credit.{same} A dash means the "
                  "suite wasn't run.", "", *table([*heads, *SUITES.values()], rows, 5)]
    if tools:
        ordered = sorted(newest(tools, key), key=lambda c: (c["build"].model, c["build"].build, c["date"]))
        rows = [[*lead(c), *card_cells(c["evals"], TOOL_SUITES, credit=True)] for c in ordered]
        lines += ["", "### Tool use", "", "Five cases each. The count is cases passed outright, which needs every step "
                  "right and a bare JSON report at the end. The percentage gives credit for correct values, including "
                  "when the report is wrapped in Markdown. The last column asks the same questions with the evidence "
                  "supplied, so no tools are needed. [Details](BENCHMARKS.md#advanced-tool-use).", "", *table([*heads, *TOOL_SUITES.values()], rows, 5)]
    if small:
        rows = []
        for card in sorted(newest(small, lambda c: (*key(c), tuple(c["evals"]))), key=lambda c: c["date"], reverse=True):
            done = ", ".join(f"{SUITES[s].lower()} {tally}" for s, tally in card["evals"].items() if s in SUITES)
            if done:
                rows.append([*lead(card), done])
        lines += ["", "### Single checks", "", "One or two suites run on their own, mostly to test a setup. "
                  "\"Same answer twice\" counts repeats that matched the first answer exactly.", "",
                  *table([*heads, "Passed"], rows, 6)]
    return lines


def study_label(item: dict) -> str:
    build = item["build"]
    return f"{build.build} ({item['org']})" if len(build.repos) > 1 else build.build


def sizes_table(store: Store) -> list[str]:
    """The September study in short: does a bigger file of the same model answer better?"""
    rows = []
    for item in sorted(store.showdown, key=lambda i: i["arm"]["artifact"]["disk_bytes"]):
        arm, build = item["arm"], item["build"]
        done = [arm["axes"].get(suite) for suite in SUITES]
        count = sum(value is not None for value in done)
        rate = {probe["probe"]: probe["gen_tps"] for probe in arm["throughput"] if probe["status"] == "ok"}
        rows.append([build.model, study_label(item), f"{arm['artifact']['disk_bytes'] / 1e9:.1f}",
                     f"{100 * arm['capability_index']:.1f}{'' if count == len(SUITES) else f' ({count} of {len(SUITES)})'}",
                     *(f"{rate[size]:.1f}" if size in rate else "" for size in ("short", "long"))])
    if not rows:
        return ["No study runs."]
    return table(["Model", "Build", "GB", "Average", "Tok/s", "Tok/s at 32K"], rows)


def showdown_section(store: Store) -> list[str]:
    if not store.showdown:
        return []
    rows = []
    for item in store.showdown:
        arm, build = item["arm"], item["build"]
        build.dates.add(item["date"])
        label = study_label(item)
        axes = arm["axes"]
        done = sum(axes.get(s) is not None for s in SUITES)
        rows.append([build.model, label, *(f"{axes[s]:.2f}" if axes.get(s) is not None else "—" for s in SUITES),
                     f"{arm['capability_index']:.3f}" if done == len(SUITES) else f"partial ({done} of {len(SUITES)})"])
    return ["## Qwen3.8 27B at different precisions", "",
            "Nine builds of one model, tested in September 2026 with thinking off, to see what lower precision costs. "
            "Almost everything passed, so the averages barely separate them. Method, speeds and conclusions are in "
            "[the study](QWEN38_SHOWDOWN.md#results).", "",
            *table(["Model", "Build", *SUITES.values(), "Average"], rows)]


# -- speed -------------------------------------------------------------------


def stream_rows(store: Store) -> list[dict]:
    found = []
    for run in newest(store.probes, lambda r: r["build"].file):
        for row in run["rows"]:
            if str(row["case"]).startswith("stream_"):
                found.append(dict(build=run["build"], date=run["date"], effort=run["effort"], row=row,
                                  size=int(row["case"].split("_")[1])))
    return found


def speed_table(store: Store, detail: bool = False) -> list[str]:
    """Every build in one row: the engine on its own, a server, and how fast llama.cpp reads a prompt."""
    engine, reading, first = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in store.speed:
        if not row["served"]:
            engine[row["build"].file].append(row["tps"])
        if row["reading"]:
            reading[row["build"].file].append(row["reading"])
    for row in store.first_mlx:
        row["build"].dates.add(row["date"])
        first[row["build"].file].append(row["tps"])
    found = {entry["build"].file: (entry["build"], entry["tps"] if entry["served"] else None, max(entry["days"]))
             for entry in lineup(store) if entry["tps"]}
    for row in store.first_mlx:
        found.setdefault(row["build"].file, (row["build"], None, row["date"]))
    rows = []
    for file, (build, served, day) in sorted(found.items(), key=lambda f: (f[1][0].model, f[1][0].gb or 0, f[0])):
        build.dates.add(day)
        alone = f"{statistics.median(engine[file]):.0f}" if file in engine else (
            f"{statistics.median(first[file]):.0f} ‡" if file in first else "")
        rows.append([build.model, build.build, size_text(build), alone, f"{served:.0f}" if served else "",
                     f"{statistics.median(reading[file]):,.0f}" if file in reading else "", *([day_text(day)] if detail else ())])
    return table(["Model", "Build", "GB", "Engine", "Server", "Reading", *(["Last tested"] if detail else ())], rows)


def speed_section(store: Store) -> list[str]:
    lines = ["## Speed", "", "Tokens per second depend on the runtime, the prompt and what counts as a token, so compare "
             "within a table and not between them.", "",
             "### Every build", "", "Tokens a second. Engine is the runtime on its own and Server is the latest figure through "
             "an HTTP server, both while writing. Reading is how fast llama.cpp takes in a prompt.", "", *speed_table(store, detail=True)]
    if store.first_mlx:
        lines += ["", "‡ From April 22, my first MLX runs. The speed was saved but not the token count behind it. Repeats "
                  "agreed within a few percent."]
    streams = stream_rows(store)
    if streams:
        rows = []
        for item in sorted(streams, key=lambda s: (s["size"], -s["row"]["output_tokens_per_second"])):
            row = item["row"]
            status = str(row["status"])
            ended = ("finished" if status == "ok" else "hit the token limit" if status == "truncated" else "timed out")
            rows.append([*names(item["build"], item["date"]), effort_text(item["effort"], item["build"]),
                         day_text(item["date"]), f"{item['size']:,}", f"{row['output_tokens_per_second']:.1f}",
                         f"{row['time_to_first_token_s']:.1f} s", f"{row['time_to_first_answer_s']:.0f} s", ended])
        lines += ["", "### Long answers at full reasoning", "",
                  "One request per row, up to 8,192 generated tokens or 480 seconds. The rate includes reasoning. "
                  "\"First answer\" is how long you wait before the reasoning ends and the reply starts.", "",
                  *table(["Model", "Build", "Thinking", "Tested", "Prompt tokens", "Output tok/s", "First token",
                          "First answer", "Ended"], rows, 4)]
    if store.lengths:
        rows = []
        merged: dict[tuple, dict] = {}
        for item in store.lengths:
            key = (item["build"].file, item["runtime"], item["thinking"], item["date"])
            entry = merged.setdefault(key, {**item, "cells": defaultdict(list)})
            for size, value in item["cells"].items():
                entry["cells"][size].append(value)
        for item in merged.values():
            item["cells"] = {s: tuple(map(statistics.median, zip(*v))) for s, v in item["cells"].items()}
        for item in sorted(merged.values(), key=lambda r: (r["date"], r["build"].model), reverse=True):
            cells = item["cells"]
            rows.append([*names(item["build"], item["date"]), item["runtime"], effort_text(item["thinking"], item["build"]),
                         day_text(item["date"]), *(f"{cells[s][0]:.1f}" if s in cells else "—" for s in (1, 8, 32)),
                         *(f"{cells[s][1]:.1f} s" if s in cells else "—" for s in (1, 8, 32))])
        lines += ["", "### By prompt length", "", "Output speed and time to first token for prompts the server hadn't "
                  "seen before. Each figure is the median of one or two requests.", "",
                  *table(["Model", "Build", "Runtime", "Thinking", "Tested", "1K tok/s", "8K tok/s", "32K tok/s",
                          "1K wait", "8K wait", "32K wait"], rows, 5)]
        if any(r["date"] == "2026-09-05" for r in merged.values()):
            lines += ["", "On September 5 the MLX 4-bit build of Qwen3.8 waited about three times as long at 8K and 32K as "
                      "the same files did under mlx_lm two weeks later. I don't know why."]
    if store.speed:
        groups = defaultdict(list)
        for row in store.speed:
            groups[(row["build"].file, row["runtime"])].append(row)
        rows = []
        for (_, runtime), items in groups.items():
            build = items[0]["build"]
            for item in items:
                build.dates.add(item["date"])
            direct = [r["tps"] for r in items if not r["served"]]
            served = [r["tps"] for r in items if r["served"]]
            waits = [r["ttft"] for r in items if r["served"] and r["ttft"]]
            rows.append([build.model, build.build, runtime, day_text(max(r["date"] for r in items)), spread(direct),
                         spread(served), f"{statistics.median(waits):.2f} s" if waits else "—", len(items)])
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        lines += ["", "### Short prompts, every build", "",
                  f"About 1,000 generated tokens, one request at a time, {span([r['date'] for r in store.speed])}. "
                  "\"Engine\" calls the runtime directly (`llama-bench` for GGUF). \"Server\" goes through the HTTP API with a prompt of "
                  "about 100 tokens, which is closer to daily use. Figures are medians, with the lowest and highest in "
                  "brackets after three or more runs. Most of these runs didn't record the thinking setting. The Ollama "
                  "rows ran the same GGUF files as llama.cpp.", "",
                  *table(["Model", "Build", "Runtime", "Last tested", "Engine tok/s", "Server tok/s", "First token",
                          "Runs"], rows, 4)]
    return lines


def spread(values: list[float]) -> str:
    if not values:
        return "—"
    middle = f"{statistics.median(values):.1f}"
    return f"{middle} ({min(values):.1f}–{max(values):.1f})" if len(values) >= 3 else middle


# -- the page and the README table -------------------------------------------


def repeat_note(store: Store) -> str:
    """The widest gap between two finished runs of one build and setting on identical tasks."""
    best = None
    for members in work_sets(store.work):
        groups = defaultdict(list)
        for run in members:
            if scored(run):
                groups[(run["build"].file, run["effort"])].append(run)
        for runs in groups.values():
            scores = [r["stats"]["macro"] for r in runs]
            if len(runs) > 1 and (best is None or max(scores) - min(scores) > best[2] - best[1]):
                best = (runs[0]["build"], min(scores), max(scores))
    if not best:
        return ""
    return (f"{best[0].model} scored {best[1]:.0%} and {best[2]:.0%} on two runs of the same everyday tasks, "
            "so treat gaps of a few points as ties.")


def render(store: Store) -> str:
    lines = [
        "# Results", "",
        "Every published result from this repo, measured on one M5 Pro MacBook Pro with 64 GB of memory.", "",
        "`llm results` generates this page from the stored runs. Edit `scripts/results_log.py`, not the page.", "",
        "## Scores", "",
        "Models with a finished score, best first. The two scores are out of 100 and come from different tests, so compare "
        "them down a column, not across. V2 shows a model's best thinking level. Everyday to Basics are the parts of "
        "version 1.", "", *scores_table(store), "", *short_section(store), "", *score_section(store), "",
        "## Earlier runs of the same tests", "",
        "Version 1 grew out of these. They used the same kinds of test, with fewer tasks and other settings, so they're a "
        "rough guide to the version 1 columns of the same name. **Everyday** is 15 tasks, **Hard** is 15 problems, "
        "**Challenge** is 6 to 18 public questions, and **Small** averages eight short suites. The details are in "
        "the sections below.", "", *earlier_table(store), "",
        "- I haven't turned these into an estimated score. Only one model without a score has enough of the parts, and "
        "where a model has both, single parts were up to 15 points apart.",
    ]
    if note := repeat_note(store):
        lines.append(f"- {note}")
    lines += [
        "",
        "## Reading the tables", "",
        "- A row is one build on one runtime with one thinking setting. Change any of those and the numbers move.",
        "- Tables group runs that can be compared. Settings, runtimes and tasks changed a lot during 2026, so numbers "
        "from different tables or dates usually can't be.",
        "- Code does all the grading, except for the [written answers](#written-answers-graded-by-another-ai) from spring 2026.",
        "- MTP builds carry a small extra head that drafts tokens ahead to speed up output.",
        "- An unfinished run shows how far it got and no score. A server that failed to start isn't a result.",
        "", *work_section(store), "", *challenge_section(store), "", *hard_section(store),
    ]
    focused = [*probes_section(store), *cards_section(store)]
    if focused:
        lines += ["", "## Focused suites", "",
                  "Small sets that each test one ability. Good builds pass nearly all of them, so they are better at "
                  "showing what's broken than at ranking. [What each suite checks](BENCHMARKS.md#quality-evals).", "",
                  *focused]
    lines += ["", *showdown_section(store), "", *written_section(store), "", *speed_section(store)]
    used = sorted((b for b in store.catalog.builds if b.dates), key=lambda b: (b.model, b.build))
    changed = {b.model: b.modified for b in used if b.modified}
    lines += ["", "## Builds tested", "", *(f"- {model} is a modified model: {what}." for model, what in changed.items()), "",
              *table(
        ["Model", "Build", "Weights", "Source", "First tested", "Last tested"],
        [[b.model, b.build, f"{b.gb:.1f} GB" if b.gb else "—",
          ", ".join(f"[{repo.split('/')[0]}](https://huggingface.co/{repo})" for repo in b.repos) or "—",
          day_text(min(b.dates)), day_text(max(b.dates))] for b in used], 6)]
    lines += [
        "", "## What isn't here", "",
        "- **llama.cpp server speeds from May 2026.** Every model read about 58 tok/s, whatever its size, so the server "
        "was probably still running a single model. The direct engine speeds from that month are fine.",
        "- **MLX speeds from April 23, 2026.** The script counted tokens wrongly, and some of its speeds are impossible.",
        "- **A few MLX builds from April 2026.** I didn't record who published them, and several people have used the same names.",
        "- **Speeds estimated from word counts.** They can be far off.",
        "- **Two sessions of written answers, and a head-to-head, from May 2026.** One cut its replies short by mistake, one had "
        "grades that couldn't be read, and the head-to-head gave every tie to the model listed first.",
        "- **Experiments with cache settings, speculative decoding and parallel requests.** They compare settings "
        "rather than models.", "",
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


README_TABLES = {"scores": scores_table, "earlier": earlier_table, "sizes": sizes_table, "april": april_table,
                 "may": may_table, "speed": speed_table}


def readme_blocks(store: Store) -> dict[str, str]:
    return {name: "\n".join(build(store)) for name, build in README_TABLES.items()}


def replace_block(text: str, name: str, block: str) -> str:
    start, end = (mark.format(name) for mark in MARKS)
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"README.md needs one {start} and one {end}")
    return text[: text.index(start) + len(start)] + f"\n\n{block}\n\n" + text[text.index(end):]


def ignored_by_git(path: Path) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(path)], check=False).returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Folder of stored runs (default: results/)")
    parser.add_argument("--check", action="store_true", help="Change nothing; exit 1 if the page is out of date")
    parser.add_argument("--everything", type=Path, metavar="FILE",
                        help="Write a local page with every model to FILE, which Git must ignore")
    args = parser.parse_args(argv)
    if not args.results.is_dir():
        raise SystemExit(f"No stored runs at {args.results}. Run a benchmark first.")
    if args.everything:
        target = args.everything.resolve()
        if target.is_relative_to(ROOT) and not ignored_by_git(target):
            raise SystemExit(f"{args.everything} isn't ignored by Git. Choose a path that is.")
        target.write_text(render(Store(args.results, Catalog(everything=True))))
        print(f"Wrote every model to {args.everything}")
        return 0
    catalog = Catalog()
    if claimed := claimed_locally(catalog):
        raise SystemExit("Nothing written. These published builds are also in the local catalog:\n  "
                         + "\n  ".join(claimed))
    store = Store(args.results, catalog)
    if not featured(store.work):
        raise SystemExit("No finished everyday-work run from a listed build, so there is nothing to put first.")
    page = render(store)
    readme = README.read_text()
    problems = page_problems(page, catalog)
    for name, block in readme_blocks(store).items():
        readme = replace_block(readme, name, block)
        problems += page_problems(block, catalog)
    if problems:
        raise SystemExit("Nothing written. The page has something that isn't on the published list:\n  "
                         + "\n  ".join(sorted(set(problems))))
    if store.skipped:
        print("Skipped, not on the published list:")
        for name, count in sorted(store.skipped.items()):
            print(f"  {name} ({count})")
    changed = [path for path, text in ((PAGE, page), (README, readme))
               if not path.exists() or path.read_text() != text]
    if store.other_versions:
        print(f"Skipped {store.other_versions} score run(s) from another version of the tasks or grading.")
    if args.check:
        for path in changed:
            print(f"Out of date: {path.relative_to(ROOT)}. Run llm results.")
        return 1 if changed else 0
    PAGE.write_text(page)
    README.write_text(readme)
    print(f"Wrote {PAGE.relative_to(ROOT)} and the README tables from {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
