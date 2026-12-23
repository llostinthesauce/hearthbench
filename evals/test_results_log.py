"""The results page: what may be published, how runs are counted, and the committed copy."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts import results_log as log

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
    page = log.render(store) + log.readme_block(store)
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
    readme.write_text(f"a\n{log.START}\n{log.END}\nb\n")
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


def committed_block():
    text = (ROOT / "README.md").read_text()
    return text[text.index(log.START): text.index(log.END)]


def test_the_committed_page_and_readme_only_name_listed_builds():
    catalog = log.Catalog()
    assert log.page_problems((ROOT / "docs" / "RESULTS.md").read_text(), catalog) == []
    assert log.page_problems(committed_block(), catalog) == []
    assert log.claimed_locally(catalog) == []


def test_the_readme_table_is_the_one_on_the_results_page():
    rows = [line for line in committed_block().splitlines() if line.startswith("|")]
    assert len(rows) > 2
    assert "\n".join(rows) in (ROOT / "docs" / "RESULTS.md").read_text()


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


def test_the_run_date_comes_from_the_nearest_dated_name(tmp_path):
    path = tmp_path / "suite-2026-12-03" / "work_20261219_101500_ab" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.touch()
    assert log.run_date(path) == "2026-12-19"
    assert log.run_date(tmp_path / "suite-2026-12-03" / "x.jsonl") == "2026-12-03"
