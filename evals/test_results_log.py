"""The results page: what may be published, how runs are counted, and the committed copy."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from scripts import results_log as log
from scripts import score_card, score_page, short_score

ROOT = Path(__file__).resolve().parents[1]
LISTED = "Fixture-9B-Q4_K_M.gguf"
OTHER = "Fixture-20B-4bit"
# An ordinary-looking name. Nothing about it says why it isn't listed.
UNLISTED = "Pinecone-9B-Q4_K_M.gguf"


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "builds.json"
    path.write_text(json.dumps({"builds": [
        dict(file=LISTED, model="Fixture 9B", build="GGUF Q4_K_M", repos=["maker/Fixture-9B-GGUF"],
             base="maker/Fixture-9B", gb=5.0),
        dict(file=OTHER, model="Fixture 20B", build="MLX 4-bit", repos=["maker/Fixture-20B-4bit"],
             base="maker/Fixture-20B", gb=11.0, aliases=["fixture20"]),
    ]}))
    return log.Catalog(path)


def task(name, group, score=1.0, status="ok", fixture="same", **extra):
    return dict(id=name, category=group, prompt=name, answer="x", rubric={"a": 1}, checks={"a": bool(score)},
                status=status, score=score if status == "ok" else None, strict=score == 1 if status == "ok" else None,
                format_ok=None, seconds=2.0, generated=10, trial=0, seed=7, fixture_sha256=fixture, **extra)


def managed(root, folder, model, rows, suite="work-v1", status="complete", planned=None, seed=7, effort="xhigh"):
    path = root / folder
    path.mkdir(parents=True)
    (path / "run-1.jsonl").write_text("".join(json.dumps({**r, "model": model}) + "\n" for r in rows))
    (path / "manifest.json").write_text(json.dumps(dict(
        suite=suite, seed=seed, repeats=1, tasks=planned or len(rows), software={"runtimes": {"oMLX": "1.0"}},
        runs=[dict(model=model, path="run-1.jsonl", status=status, effort=effort)])))


def work_rows(score=1.0, fixture="same"):
    return [task("t" + group, group, score, fixture=fixture) for group in log.WORK_GROUPS
            if group not in ("tool_workflows", "pi_workspace")] + [
        {**task("t" + group, group, score, fixture=fixture), "checks": {"inspected_files": True}}
        for group in ("tool_workflows", "pi_workspace")]


def speed_row(model, **changes):
    row = dict(timestamp="2026-07-01T10:00:00", run_id="r1", model_name=model, backend="LLAMACPP_API",
               pass_name="pass_2_normal", gen_tokens="1024", gen_tps="33.3", ttft_s="0.2", status="ok",
               concurrency="1", mtp="off", token_count_method="openai_usage")
    return {**row, **changes}


def every_shape(root, model, tag):
    """One stored run of each kind the importer reads."""
    managed(root, f"{tag}-work-20260701", "omlx/" + model, work_rows())
    managed(root, f"{tag}-quiz-20260701", "omlx/" + model, [task("aime_0", "aime")], suite="challenge-v1")
    extra = root / f"{tag}-more-20260701"
    extra.mkdir()
    probe = dict(alias=model, model=model, effort="xhigh", error=False, seconds=1.0)
    (extra / "probes.jsonl").write_text("".join(json.dumps({**probe, **r}) + "\n" for r in (
        dict(case="tc_one", suite="toolcall", passed=True, answer="x"),
        dict(case="stream_1024", status="ok", output_tokens_per_second=20.0, time_to_first_token_s=1.0,
             time_to_first_answer_s=9.0))))
    (extra / "hard.jsonl").write_text(json.dumps(dict(
        id="math_one", model=model, effort="xhigh", passed=True, format=True, turns=[], error="", seconds=3.0)) + "\n")
    (extra / f"quality_{tag}.json").write_text(json.dumps(dict(
        model=model, backend="llamacpp", generated_at="2026-07-01T00:00:00", thinking="disabled",
        evals=[dict(eval="niah", cases=4, scored=4, strict_pass_rate=0.75, mean_score=0.8)])))
    with (extra / "speed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(speed_row(model)))
        writer.writeheader()
        writer.writerow(speed_row(model))
    (extra / "requests.jsonl").write_text(json.dumps(dict(
        profile_id="local_practical", model=model, concurrency=1, cache_state="cold", status="ok", thinking="xhigh",
        target_input_tokens=1000, output_tokens_per_second=21.0, time_to_first_token_s=1.5)) + "\n")
    lengths = root / f"{tag}-lengths-20260701"
    lengths.mkdir()
    (lengths / "manifest.json").write_text(json.dumps(dict(model=model, backend="omlx", no_thinking=True)))
    (lengths / "summary.json").write_text(json.dumps([dict(
        target_input=8192, cache="fresh", valid=2, output_tokens_per_second=19.0, time_to_first_answer_s=4.0)]))
    study = root / f"{tag}-study"
    study.mkdir()
    (study / "summary.json").write_text(json.dumps(dict(mode="core", generated_at="2026-07-01", arms=[dict(
        status="complete", capability_index=0.9, axes={"niah": 0.9},
        artifact=dict(repo=f"someone/{model.removesuffix('.gguf')}", quant_label="Q4_K_M"))])))


# -- the published list -----------------------------------------------------


def test_an_unlisted_model_never_reaches_the_page_from_any_kind_of_run(tmp_path, catalog):
    runs = tmp_path / "runs"
    every_shape(runs, OTHER, "good")
    every_shape(runs, UNLISTED, "bad")
    store = log.Store(runs, catalog)
    page = "\n".join([log.render(store), *log.readme_blocks(store).values()])
    assert "Pinecone" not in page and "someone/" not in page
    assert log.page_problems(page, catalog) == []
    # The same shapes were read for the listed build, so the test isn't passing on empty input.
    for kind in ("work", "challenge", "probes", "hard", "cards", "speed", "lengths"):
        assert len(getattr(store, kind)) == (2 if kind == "lengths" else 1), kind
    assert store.skipped[UNLISTED] >= 7


@pytest.mark.parametrize("label", ["Fixture-9B-Q4_K_M-tuned.gguf", "fixture-9b-q4_k_m.gguf", "Fixture-9B-Q4_K_M",
                                   "My-Fixture-9B-Q4_K_M.gguf", "", None])
def test_only_an_exact_name_matches(catalog, label):
    assert catalog.find(label) is None


def test_a_path_or_backend_prefix_does_not_hide_a_listed_name(catalog):
    assert catalog.find("omlx/" + OTHER) is catalog.find("fixture20") is catalog.find(f"models/maker/{OTHER}/")


def test_the_right_file_name_from_another_repository_is_refused(catalog):
    assert catalog.find("models/maker/Fixture-9B-GGUF/" + LISTED)
    assert catalog.find("llamacpp/" + LISTED)
    assert catalog.find("models/someone/Pinecone-GGUF/" + LISTED) is None

@pytest.mark.parametrize("label", [
    f"someone/{OTHER}", f"models/someone/{OTHER}", f"/models/maker/someone/{OTHER}", "someone/fixture20",
    f"someone/{LISTED}", f"Other-9B-GGUF/{LISTED}"])
def test_a_listed_name_in_another_publishers_folder_is_refused(catalog, label):
    assert catalog.find(label) is None


@pytest.mark.parametrize("label", [
    f"maker/{OTHER}", f"/models/maker/{OTHER}", f"omlx/{OTHER}", f"/models/mlx/{OTHER}", "omlx/fixture20"])
def test_an_mlx_build_is_found_under_its_own_publisher_or_a_backend_prefix(catalog, label):
    assert catalog.find(label).file == OTHER


@pytest.mark.parametrize("text", [
    "| Model | Build | Score |\n|---|---|---:|\n| Pinecone 9B | GGUF Q4_K_M | 1 |",
    "| Model | Build | Score |\n|---|---|---:|\n| Fixture 9B | MLX 4-bit | 1 |",
    "| Model | Score |\n|---|---:|\n| Pinecone 9B, GGUF Q4_K_M | 1 |",
    "[x](https://huggingface.co/someone/Pinecone-9B)",
    "see /" + "Users/someone/results",
    "see /" + "home/someone/results",
    "http://127.0.0.1:8080",
])
def test_the_page_check_catches_what_is_not_listed(catalog, text):
    assert log.page_problems(text, catalog)


def test_nothing_is_written_when_the_page_check_fails(tmp_path, catalog, monkeypatch):
    every_shape(tmp_path / "runs", OTHER, "good")
    page, readme = tmp_path / "RESULTS.md", tmp_path / "README.md"
    page.write_text("old page")
    readme.write_text("a\n" + "\n".join(mark.format(name) for name in log.README_TABLES for mark in log.MARKS) + "\nb\n")
    before = readme.read_text()
    monkeypatch.setattr(log, "PAGE", page)
    monkeypatch.setattr(log, "README", readme)
    monkeypatch.setattr(log, "ROOT", tmp_path)
    monkeypatch.setattr(log, "Catalog", lambda *a, **k: catalog)
    good = log.render
    monkeypatch.setattr(log, "render", lambda store: good(store) + "\n| Model | Build |\n|---|---|\n| Pinecone | x |\n")
    with pytest.raises(SystemExit, match="Nothing written"):
        log.main(["--results", str(tmp_path / "runs")])
    assert page.read_text() == "old page" and readme.read_text() == before
    monkeypatch.setattr(log, "render", good)
    assert log.main(["--results", str(tmp_path / "runs"), "--check"]) == 1
    assert page.read_text() == "old page"
    assert log.main(["--results", str(tmp_path / "runs")]) == 0
    assert "Fixture 20B" in page.read_text() and "Fixture 20B" in readme.read_text()
    assert readme.read_text().startswith("a\n") and readme.read_text().endswith("\nb\n")
    assert log.main(["--results", str(tmp_path / "runs"), "--check"]) == 0


def test_a_build_claimed_by_the_local_catalog_is_reported(tmp_path, catalog):
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"model_families": [{"gguf_patterns": ["Fixture-9B.*\\.gguf$"], "mlx_patterns": []}]}))
    assert log.claimed_locally(catalog, local) == [f"maker/Fixture-9B-GGUF/{LISTED}"]
    assert log.claimed_locally(catalog, tmp_path / "missing.json") == []
    catalog.builds[0].modified = "Fixture 9B, fine-tuned"  # listed on purpose
    assert log.claimed_locally(catalog, local) == []


def test_the_local_catalog_is_matched_whatever_the_case(tmp_path, catalog):
    # Model discovery ignores case, so a lower-case pattern has to count here too.
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"model_families": [{"mlx_patterns": ["fixture-20b"]}]}))
    assert log.claimed_locally(catalog, local) == [f"maker/{OTHER}/{OTHER}"]


def test_the_full_local_page_is_refused_where_git_would_publish_it(tmp_path):
    (tmp_path / "runs").mkdir()
    with pytest.raises(SystemExit, match="isn't ignored"):
        log.main(["--results", str(tmp_path / "runs"), "--everything", str(ROOT / "docs" / "EVERYTHING.md")])
    assert not (ROOT / "docs" / "EVERYTHING.md").exists()


# -- the committed copy ------------------------------------------------------


def committed_blocks():
    text = (ROOT / "README.md").read_text()
    return [text[text.index(log.MARKS[0].format(name)) + len(log.MARKS[0].format(name)): text.index(log.MARKS[1].format(name))]
            for name in log.README_TABLES]


def test_the_committed_page_and_readme_only_name_listed_builds():
    catalog = log.Catalog()
    assert log.page_problems((ROOT / "docs" / "RESULTS.md").read_text(), catalog) == []
    assert all(log.page_problems(block, catalog) == [] for block in committed_blocks())
    assert log.claimed_locally(catalog) == []


def cells(line):
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_readme_tables_are_the_ones_on_the_results_page():
    page, readme = log.PAGE.read_text(), log.README.read_text()
    tables = dict(zip(log.README_TABLES, (block.strip().splitlines() for block in committed_blocks()), strict=True))
    assert all(len(lines) > 2 for lines in tables.values())
    for name in ("scores", "earlier", "may"):
        assert "\n".join(tables[name]) in page, name
    # Only models with a score are in the score table, and every one has both.
    assert all(all(cells(line)) for line in tables["scores"][2:])
    # The speed table has every build the page lists, once.
    listed = page[page.index("## Builds tested"): page.index("## What isn't here")]
    builds = [cells(line)[:2] for line in listed.splitlines() if line.startswith("| ")][1:]
    assert sorted(builds) == sorted(cells(line)[:2] for line in tables["speed"][2:])
    # A fine-tune is never shown as an original release.
    changed = {build.model for build in log.Catalog().builds if build.modified} & {model for model, _ in builds}
    assert changed and all(f"- {model} is a modified model: " in page for model in changed)
    assert all(model.removesuffix(" 27B") in readme[readme.index("<!-- results:speed:end"):] for model in changed)


# -- counting ----------------------------------------------------------------


def test_an_unfinished_run_gets_no_score(tmp_path, catalog):
    managed(tmp_path, "done-20260701", "omlx/" + OTHER, work_rows(0.5))
    managed(tmp_path, "cut-20260702", "omlx/" + LISTED, work_rows()[:2], status="interrupted", planned=6)
    store = log.Store(tmp_path, catalog)
    line = next(x for x in log.work_section(store) if x.startswith("| Fixture 9B"))
    assert "2/6 | partial | — | — | —" in line
    assert [r["build"].model for r in log.featured(store.work)] == ["Fixture 20B"]


def test_a_truncated_task_also_withholds_the_score(tmp_path, catalog):
    rows = work_rows()
    rows[0] = task(rows[0]["id"], rows[0]["category"], status="truncated")
    managed(tmp_path, "run-20260701", "omlx/" + OTHER, rows)
    assert log.featured(log.Store(tmp_path, catalog).work) == []


def test_only_identical_tasks_share_a_table_and_the_latest_run_leads(tmp_path, catalog):
    managed(tmp_path, "a-20260701", "omlx/" + OTHER, work_rows(0.25))
    managed(tmp_path, "b-20260703", "omlx/" + OTHER, work_rows(0.75))
    managed(tmp_path, "c-20260702", "omlx/" + LISTED, work_rows(0.5))
    managed(tmp_path, "d-20260709", "omlx/" + OTHER, work_rows(1.0, fixture="changed"))
    store = log.Store(tmp_path, catalog)
    assert sorted(len(members) for members in log.work_sets(store.work)) == [1, 3]
    assert [(r["build"].model, r["stats"]["macro"]) for r in log.featured(store.work)] == [
        ("Fixture 20B", 0.75), ("Fixture 9B", 0.5)]
    assert "25% and 75%" in log.repeat_note(store)


def test_a_cut_off_answer_counts_and_a_failed_request_does_not(tmp_path, catalog):
    rows = [task("aime_0", "aime"), task("mmlu_pro_0", "mmlu_pro", status="truncated"),
            task("swe", "swe_patch", status="request_failed"), {**task("lcb", "livecodebench_trace", 0.0)}]
    managed(tmp_path, "quiz-20260701", "omlx/" + OTHER, rows, suite="challenge-v1")
    entry = log.challenge_totals(log.Store(tmp_path, catalog))[OTHER]
    assert (entry["right"], entry["asked"], entry["cut"], entry["failed"]) == (1, 3, 1, 1)
    assert log.right_of(rows) == "1/3"


def test_a_wrapped_answer_is_right_but_not_exact(tmp_path, catalog):
    row = {**task("aime_0", "aime", 0.0), "answer": "**70**", "rubric": {"answer": "70"}, "checks": {"answer": False}}
    managed(tmp_path, "quiz-20260701", "omlx/" + OTHER, [row], suite="challenge-v1")
    entry = log.challenge_totals(log.Store(tmp_path, catalog))[OTHER]
    assert (entry["right"], entry["exact"]) == (1, 0)


def test_missing_answers_stay_visible():
    assert str(log.Tally(6, 6, 12, 1.0)) == "6/6 (6 more gave no answer)"
    assert str(log.Tally(3, 4, 4, 0.9)) == "3/4"


@pytest.mark.parametrize("changes, usable", [
    ({}, True),
    ({"token_count_method": "word_fallback"}, False),
    ({"token_count_method": ""}, False),
    ({"backend": "LLAMACPP_RAW", "token_count_method": ""}, True),
    ({"backend": "OLLAMA", "token_count_method": ""}, True),
    ({"backend": "MLX"}, False),
    ({"pass_name": "pass_2_med"}, True),
    ({"timestamp": "2026-05-08T10:00:00"}, False),
    ({"timestamp": "2026-05-08T10:00:00", "backend": "LLAMACPP_RAW"}, True),
    ({"gen_tokens": "21"}, False),
    ({"concurrency": "4"}, False),
    ({"mtp": "on"}, False),
    ({"status": "error:rc1"}, False),
    ({"pass_name": "pass_1_micro"}, False),
])
def test_which_speed_rows_are_used(changes, usable):
    assert log.usable_speed(speed_row(LISTED, **changes)) is usable


def test_a_copied_speed_file_is_counted_once(tmp_path, catalog):
    for name in ("one", "two"):
        with (tmp_path / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(speed_row(LISTED)))
            writer.writeheader()
            writer.writerow(speed_row(LISTED))
    assert len(log.Store(tmp_path, catalog).speed) == 1


# -- the score ---------------------------------------------------------------


def score_run(root, folder, model, share=1.0, drop=0, **changes):
    path = root / folder
    path.mkdir(parents=True)
    rows = []
    for part in log.hearth_score.PARTS:
        for i in range(part.tasks):
            good = i < share * part.tasks
            rows.append(dict(part=part.name, id=f"{part.name}_{i // 2}_r{i % 2}", trial=0, category=part.name,
                             status="ok", credit=float(good), exact=good, answer="same" if good or i % 2 == 0 else "no",
                             seconds=30.0, generated=100, prompt_tokens=10))
    (path / "run-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[: len(rows) - drop]))
    (path / "manifest.json").write_text(json.dumps({**dict(
        suite="score-v1", quick=False, model="mlx/" + model, effort="enabled", runtime="mlx_vlm 1.0", path="run-1.jsonl",
        context=65536,
        tasks_sha256=log.hearth_score.tasks_sha(), graders_sha256=log.hearth_score.GRADERS[-1],
        speed=dict(output_tokens_per_second=44.4, time_to_first_token_s=0.5),
        sessions=[dict(started=f"{folder[-8:-4]}-{folder[-4:-2]}-{folder[-2:]}T10:00:00")]), **changes}))


def test_a_finished_score_leads_the_page_and_the_readme(tmp_path, catalog):
    score_run(tmp_path, "score_20260701", OTHER)
    managed(tmp_path, "work-20260601", "llamacpp/" + LISTED, work_rows())
    store = log.Store(tmp_path, catalog)
    page, block = log.render(store), "\n".join(log.score_glance(store))
    row = "| Fixture 20B, MLX 4-bit | **100 ± "
    assert row in page and row in block and "1 h 27 min" in block
    assert page.index("## Hearthbench score v1") < page.index("## Earlier runs of the same tests")
    assert "| Fixture 20B | MLX 4-bit | mlx_vlm 1.0 | on | 64K | Jul 1, 2026 |" in page
    assert log.page_problems(page, catalog) == []


def test_an_unfinished_score_run_shows_how_far_it_got(tmp_path, catalog):
    score_run(tmp_path, "score_20260701", OTHER, drop=4)
    store = log.Store(tmp_path, catalog)
    assert "No model has finished a score run yet." in log.score_glance(store)
    assert "partial (170/174)" in "\n".join(log.score_section(store))


def test_the_latest_finished_run_wins_even_if_it_scored_lower(tmp_path, catalog):
    score_run(tmp_path, "score_20260701", OTHER, share=1.0)
    score_run(tmp_path, "score_20260801", OTHER, share=0.0)
    score_run(tmp_path, "score_20260901", OTHER, drop=1)
    (run,) = log.best_known(log.Store(tmp_path, catalog))
    assert run["date"] == "2026-08-01" and run["score"] == 0


@pytest.mark.parametrize("changes", [dict(quick=True), dict(tasks_sha256="0"), dict(graders_sha256="0"),
                                     dict(suite="score-v0", tasks_sha256="0")])
def test_quick_checks_and_other_versions_are_never_shown(tmp_path, catalog, changes):
    score_run(tmp_path, "score_20260701", OTHER, **changes)
    assert log.Store(tmp_path, catalog).scores == []


def test_an_unlisted_model_with_a_score_stays_off_the_page(tmp_path, catalog):
    score_run(tmp_path, "score_20260701", "Pinecone-20B-4bit")
    store = log.Store(tmp_path, catalog)
    assert "Pinecone" not in "\n".join(log.score_section(store)) and store.skipped == {"Pinecone-20B-4bit": 1}
    assert log.page_problems("| Part | Weight | Pinecone 20B, MLX 4-bit |\n|---|---:|---:|\n", catalog)


def test_the_scorecard_shows_listed_models_and_marks_the_best(tmp_path, catalog):
    score_run(tmp_path, "score_20260701", OTHER)
    score_run(tmp_path, "score_20260702", LISTED, share=0.5)
    score_run(tmp_path, "score_20260703", "Pinecone-20B-4bit")
    runs = log.best_known(log.Store(tmp_path, catalog))
    page = score_card.card(runs)
    assert page.index("Fixture 20B") < page.index("Fixture 9B") and "Pinecone" not in page
    assert page.count('class="cell best"') == len(log.hearth_score.GROUPS)
    assert ">11</span>" in page and "Last tested Jul 2, 2026" in page


# -- version 2 and the runs before the score ---------------------------------


def short_run(root, folder, model, levels=("off", "on"), rounds=3, share=lambda level, kind, number: 1.0, **changes):
    path = root / folder
    path.mkdir(parents=True)
    rows = [dict(level=level, kind=kind, round=number, id=f"{kind}_{number}", status="ok", checks={"secret_check": True},
                 credit=share(level, kind, number), answer="SECRET ANSWER", detail="", finish="stop", seconds=60.0,
                 generated=100, prompt_tokens=10, thinking_chars=0 if level == "off" else 50, kept_thinking=False,
                 turns=[{"tools": [{"name": "SECRET TOOL", "arguments": {}}]}], model=model, at="2026-07-01T10:00:00")
            for number in range(rounds) for level in levels for kind in short_score.KINDS]
    (path / "run-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path / "manifest.json").write_text(json.dumps({**dict(
        suite=short_score.SUITE, model="mlx/" + model, runtime="mlx_vlm 1.0", fingerprint=short_score.FINGERPRINTS[-1], rounds=3, levels=list(levels),
        sessions=[dict(started="2026-07-01T09:00:00")]), **changes}))


def test_version_2_shows_every_level_and_marks_the_best(tmp_path, catalog):
    short_run(tmp_path, "v2-20260701", OTHER, share=lambda level, kind, number: 0.25 if level == "off" else 1.0)
    short_run(tmp_path, "v2-20260702", "Pinecone-20B-4bit")
    short_run(tmp_path, "v2-20260703", LISTED, suite="short-draft")  # the name the first runs used
    store = log.Store(tmp_path, catalog)
    assert len(store.short) == 2
    row = next(line for line in log.short_glance(store) if "Fixture 20B" in line)
    assert "| 25 ± " in row and "| **100 ± " in row
    page = log.render(store)
    assert "Pinecone" not in page and page.index("## Hearthbench score v2") < page.index("## Hearthbench score v1")
    assert log.page_problems(page, catalog) == []


def test_an_unfinished_version_2_run_says_how_far_it_got(tmp_path, catalog):
    short_run(tmp_path, "v2-20260701", OTHER, rounds=1)
    glance = "\n".join(log.short_glance(log.Store(tmp_path, catalog)))
    assert "100 so far, 1 of 3 rounds" in glance and "**" not in glance


def test_the_interactive_page_carries_numbers_and_nothing_else(tmp_path, catalog):
    short_run(tmp_path, "v2-20260701", OTHER)
    short_run(tmp_path, "v2-20260702", "Pinecone-20B-4bit")
    runs = log.short_runs(log.Store(tmp_path, catalog))
    page = score_page.page(runs)
    assert "Fixture 20B" in page and not re.search(r"SECRET|secret_check|Pinecone|run-1", page)
    assert not [problem for problem in log.page_problems(page, catalog) if problem.startswith("local detail")]
    (model,) = score_page.numbers(runs)["models"]
    assert model["levels"][0]["questions"]["logic"] == [[1.0, 60, 100, 0, 0]] * 3
    assert 'class="still"' in score_page.page(runs, still=True)
    assert "/*DATA*/" not in page and all(level["slow"] == 0 for level in model["levels"])
    assert set(score_page.ABOUT) == set(short_score.KINDS)


def test_a_time_known_to_be_too_long_is_starred(tmp_path, catalog, monkeypatch):
    short_run(tmp_path, "v2-20260701", OTHER)
    runs = log.short_runs(log.Store(tmp_path, catalog))
    monkeypatch.setattr(score_page, "SLOW", {runs[0]["build"].file: "on"})
    assert [level["slow"] for level in score_page.numbers(runs)["models"][0]["levels"]] == [0, 1]


def test_the_committed_interactive_page_only_names_listed_builds():
    data = json.loads(re.search(r"const DATA = (.*);\n", (ROOT / "docs" / "index.html").read_text()).group(1))
    listed = {(build.model, build.build) for build in log.Catalog().builds}
    assert data["models"] and {(model["name"], model["build"]) for model in data["models"]} <= listed


def test_a_version_2_run_with_other_questions_is_left_out(tmp_path, catalog):
    short_run(tmp_path, "v2-20260701", OTHER, fingerprint="something else")
    store = log.Store(tmp_path, catalog)
    assert store.short == [] and store.other_versions == 1


def test_only_scored_models_are_in_the_score_table_and_the_rest_are_below(tmp_path, catalog):
    every_shape(tmp_path / "runs", OTHER, "good")
    managed(tmp_path / "runs", "work-20260801", "llamacpp/" + LISTED, work_rows(0.5))
    short_run(tmp_path / "runs", "v2-20260701", OTHER, share=lambda level, kind, number: 0.25 if level == "off" else 1.0)
    store = log.Store(tmp_path / "runs", catalog)
    # The best thinking level counts, and an earlier run never fills a version 1 column.
    lines = log.scores_table(store)
    assert len(lines) == 3 and lines[2].startswith("| Fixture 20B | **100** |  |  |  |")
    assert log.earlier_table(store)[2:] == ["| Fixture 20B | MLX 4-bit | 100% | 100% | 100% |  |",
                                            "| Fixture 9B | GGUF Q4_K_M | 50% |  |  |  |"]
    assert len(log.speed_table(store)) == 3  # only one of them has a speed
    titles = list(log.hearth_score.GROUPS.values())
    assert all(title.startswith(short) for title, short in zip(titles, log.LINEUP[2:7], strict=True))


def speed_file(path, *rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_the_speed_table_keeps_engine_server_ollama_and_first_runs_apart(tmp_path, catalog):
    speed_file(tmp_path / "a.csv",
               speed_row(LISTED, run_id="1", backend="GGUF", gen_tps="50", prompt_tps="900"),
               speed_row(LISTED, run_id="2", gen_tps="40", prompt_tps="7"),
               speed_row(LISTED, run_id="3", backend="OLLAMA", gen_tps="10", prompt_tps="7"),
               speed_row(OTHER, run_id="4", backend="MLX", pass_name="pass_2_long", gen_tps="93.3", gen_tokens="0",
                         timestamp="2026-04-22T21:00:00"),
               speed_row(OTHER, run_id="5", backend="MLX", pass_name="pass_2_long", gen_tps="578",
                         timestamp="2026-04-23T16:00:00"))
    store = log.Store(tmp_path, catalog)
    assert log.speed_table(store)[2:] == ["| Fixture 20B | MLX 4-bit | 11 | 93 ‡ |  |  |",
                                          "| Fixture 9B | GGUF Q4_K_M | 5 | 50 | 40 | 900 |"]
    assert "| Fixture 9B | GGUF Q4_K_M | Ollama |" in "\n".join(log.speed_section(store))


def written(root, stamp, model, marks):
    """marks: one mark out of 10 per question. None is an unreadable grade and "" an answer that never arrived."""
    (root / f"responses_{stamp}.json").write_text(json.dumps(dict(
        responses=[dict(model_key=model, prompt_id=name, response="" if mark == "" else "SECRET " * 40)
                   for name, mark in marks.items()],
        judgements=[dict(model_key=model, prompt_id=name, correctness=mark or 0, depth=mark or 0, clarity=mark or 0,
                         verdict="[parse error] SECRET" if mark is None else "SECRET") for name, mark in marks.items()])))


def test_written_answers_leave_out_what_was_never_graded(tmp_path, catalog, monkeypatch):
    monkeypatch.setattr(log, "WRITTEN", {"20260401_100000": "April", "20260402_100000": "April",
                                         "20260501_100000": "May", "20260502_100000": "May"})
    written(tmp_path, "20260401_100000", LISTED, dict(R1=10, C1=6, G1=None))
    written(tmp_path, "20260402_100000", LISTED, dict(R1=5, C1=5, G1=""))
    written(tmp_path, "20260403_100000", LISTED, dict(R1=1))  # a session that isn't on the list
    written(tmp_path, "20260501_100000", LISTED, dict(R1=10, C1=6))
    written(tmp_path, "20260502_100000", OTHER, dict(R1=8, C1=None))
    store = log.Store(tmp_path, catalog)
    assert log.april_table(store)[2:] == ["| Fixture 9B | GGUF Q4_K_M | 50 | 80 | 2 |"]
    # R1 averages 90 and C1 averages 60, so 75 is usual. One model did 5 better than usual and the other 10 worse.
    assert [(build.model, round(score), count) for build, score, count in log.may_scores(store)] == [
        ("Fixture 9B", 80, 2), ("Fixture 20B", 65, 1)]
    page = "\n".join(log.written_section(store))
    assert "SECRET" not in page and log.page_problems(page, catalog) == []


def test_the_guide_lists_the_real_weights():
    guide = (ROOT / "docs" / "SCORE.md").read_text()
    for part in log.hearth_score.PARTS:
        assert any(line.startswith(f"| {part.title}") and line.endswith(f"| {part.tasks} | {part.weight:g} |")
                   for line in guide.splitlines()), part.title
    assert f"set of {sum(part.tasks for part in log.hearth_score.PARTS)} tasks" in guide


def test_the_run_date_comes_from_the_nearest_dated_name(tmp_path):
    path = tmp_path / "suite-2026-12-03" / "work_20261219_101500_ab" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.touch()
    assert log.run_date(path) == "2026-12-19"
    assert log.run_date(tmp_path / "suite-2026-12-03" / "x.jsonl") == "2026-12-03"


def test_saved_everyday_answers_are_graded_with_the_current_checks(catalog, tmp_path):
    from evals.offline.work_samples import build_cases

    sample = next(case for case in build_cases(7) if case.case_id == "data_weighted_metric")
    rows = work_rows()
    old = {**task(sample.case_id, sample.category, 0.0), "prompt": sample.prompt, "rubric": sample.rubric,
           "checks": dict.fromkeys(sample.rubric, False), "answer": "I couldn't work this out."}
    opened, delivered = re.findall(r"(\d+) (?:opened|delivered)", " ".join(sample.rubric.values()))
    right = {**old, "answer": f"Opened: {opened}. Delivered: {delivered}."}
    managed(tmp_path / "results", "work-20260701", "omlx/" + LISTED, [*rows, old])
    managed(tmp_path / "results", "work-20260702", "omlx/" + LISTED, [*rows, right])
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.jsonl")}
    graded = {run["date"]: run["rows"][-1]["score"] for run in log.Store(tmp_path / "results", catalog).work}
    assert graded == {"2026-07-01": 0.0, "2026-07-02": 0.5}
    # A task whose wording has changed keeps the grade it was given, and no file is touched.
    assert log.work_report.regrade({**right, "prompt": "An earlier wording."})["score"] == 0.0
    assert before == {path: path.read_bytes() for path in tmp_path.rglob("*.jsonl")}
