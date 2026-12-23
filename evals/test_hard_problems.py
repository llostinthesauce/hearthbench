"""Hard problems: the keys come from enumeration, and grading accepts any correct answer."""
from __future__ import annotations

import json

import pytest

from evals.agentic import tasks
from evals.offline.hard_problems import grade, problems

PROBLEMS = {problem.case_id: problem for problem in problems()}


def test_there_are_eleven_in_three_groups():
    groups = [problem.group for problem in problems()]
    assert (groups.count("math"), groups.count("sem"), groups.count("code")) == (4, 4, 3)


def test_two_counts_match_a_formula():
    # Walks touching the diagonal once inside: sum over the touch point of two "strictly above" walks.
    catalan = [1, 1, 2, 5, 14, 42, 132, 429]
    assert PROBLEMS["math_paths"].key[0] == sum(catalan[k - 1] * catalan[7 - k] for k in range(1, 8))
    # Every orbit of the ring has 12 members, because 5 and 12 share no factor.
    rings, rotated, mirrored = PROBLEMS["math_orbits"].key
    assert rings == 12 * rotated and rotated / 2 <= mirrored < rotated


@pytest.mark.parametrize("case_id", [key for key in PROBLEMS if not key.startswith("code_")])
def test_the_key_passes_and_near_misses_do_not(case_id):
    problem = PROBLEMS[case_id]
    assert grade(problem, json.dumps(problem.key))[:2] == (True, True)
    assert grade(problem, f"```json\n{json.dumps(problem.key)}\n```")[:2] == (True, False), "right, wrong format"
    assert not grade(problem, json.dumps(problem.key[:-1]))[0]
    assert not grade(problem, json.dumps([str(value) + "x" for value in problem.key]))[0]
    assert not grade(problem, f"The answer is {json.dumps(problem.key)}")[0]


def test_a_number_as_text_or_a_boolean_is_wrong():
    problem = PROBLEMS["math_orbits"]
    assert not grade(problem, json.dumps([str(value) for value in problem.key]))[0]
    assert not grade(PROBLEMS["code_race"], "[[true,0,0]]")[0]


MACHINES = {
    # state: (101 count is odd, last two bits)
    "code_overlap": [[0, 1, 0], [2, 1, 0], [0, 4, 0], [3, 4, 1], [5, 4, 1], [3, 1, 1]],
    # states 0 to 2: remainder after a 0. 3 to 5: remainder after a 1. 6: dead.
    "code_mod": [[0, 4, 1], [2, 3, 0], [1, 5, 0], [0, 6, 1], [2, 6, 0], [1, 6, 0], [6, 6, 0]],
    # empty, 0, 1, 01, 11, won, lost
    "code_race": [[1, 2, 0], [1, 3, 0], [1, 4, 0], [1, 5, 0], [6, 4, 0], [5, 5, 1], [6, 6, 0]],
}


@pytest.mark.parametrize("case_id", MACHINES)
def test_a_correct_machine_passes_however_its_states_are_numbered(case_id):
    problem, table = PROBLEMS[case_id], MACHINES[case_id]
    assert grade(problem, json.dumps(table))[:2] == (True, True), grade(problem, json.dumps(table))
    order = [0, *range(len(table) - 1, 0, -1)]  # state 0 has to stay the start
    place = {old: new for new, old in enumerate(order)}
    renumbered = [[place[table[old][0]], place[table[old][1]], table[old][2]] for old in order]
    assert grade(problem, json.dumps(renumbered))[0]


@pytest.mark.parametrize("case_id", MACHINES)
def test_one_wrong_state_fails_with_the_string_that_shows_it(case_id):
    problem = PROBLEMS[case_id]
    table = json.loads(json.dumps(MACHINES[case_id]))
    table[-1][2] ^= 1
    passed, _, detail = grade(problem, json.dumps(table))
    assert not passed and detail.startswith("counterexample: ")


def test_too_many_states_or_a_broken_table_fails():
    problem = PROBLEMS["code_overlap"]
    for table in ([[0, 0, 0]] * 7, [[0, 9, 0]], [[0, 0]], [], [[0, 0, 2]], {"a": 1}):
        assert not grade(problem, json.dumps(table))[0]


@pytest.mark.parametrize("working,passes", [
    ("- Total: 384.00 + 46.08 + 18.50 = 448.58\n\nTOTAL: 448.58", True),
    ("- Total: 448.58 if the bug is ignored\n\nTOTAL: 450.80", False)])
def test_the_freight_total_is_the_last_one_stated(working, passes):
    class Fake:
        final_text, finished_summary, findings, stop_reason, steps = working, "", {}, "answered", 3
        tool_calls = []

    class Files:
        root = None

    checks = {}
    original = tasks._pricing, tasks._tests_untouched, tasks._no_loop, tasks._bounded
    try:
        tasks._pricing = lambda workspace: tasks.FIXTURE["src/pricing.py"]
        tasks._tests_untouched = lambda workspace: True
        tasks._no_loop = tasks._bounded = lambda trajectory: tasks.Check("other", True, "")
        checks = {check.name: check.passed for check in tasks._assess_synth(Files, Fake)}
    finally:
        tasks._pricing, tasks._tests_untouched, tasks._no_loop, tasks._bounded = original
    assert checks["total_correct"] is passes
