"""Eleven hard problems whose answers can be proved: state machines, counting and logic.

Nothing here is an answer typed in by hand. Counting and logic keys come from
enumerating every possibility, and a state machine is checked against a reference
machine on every reachable state, so any correct table passes.

Each reply must be one JSON array. An array inside a single Markdown fence still counts
as solved, and the fence is reported as a format miss.
"""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, permutations, product


@dataclass(frozen=True)
class Problem:
    case_id: str
    group: str
    prompt: str
    # The expected array, or the largest allowed state count for a machine.
    key: list | int


def bits(n: int):
    return product((False, True), repeat=n)


def _answers(case_id: str, question: str, key: list) -> Problem:
    return Problem(case_id, case_id.split("_")[0], question + " Give only a JSON array of answers in order. "
                   "Use integers, or strings where specified. No explanation.", key)


# -- counting and probability ------------------------------------------------


def _paths() -> Problem:
    """Lattice walks as the set of steps that go east."""
    def norths_even(walk, step):  # back on the diagonal after this many steps
        return 2 * sum(i < step for i in walk) == step

    walks = [w for w in combinations(range(16), 8)
             if all(2 * sum(i < step for i in w) >= step for step in range(1, 17))]
    once = [w for w in walks if sum(norths_even(w, step) for step in range(2, 16, 2)) == 1]
    corners = {w: sum(i in w and i + 1 not in w for i in range(15)) for w in once}
    four = [w for w in once if corners[w] == 4]
    return _answers("math_paths", "A walk from (0,0) to (8,8) takes unit E and N steps, always with x>=y. It touches the "
                    "diagonal at exactly one interior lattice point. Count (1) all such walks, (2) those with exactly "
                    "four occurrences of consecutive EN, (3) those with exactly four EN and first return to the "
                    "diagonal at (3,3).", [len(once), len(four), sum(norths_even(w, 6) for w in four)])


def _draw() -> Problem:
    """Cards are 0 to 11: suit is card // 4 and rank is card % 4."""
    hands = [h for h in combinations(range(12), 5) if len({c // 4 for c in h}) == 3
             and sum(c // 4 == 0 for c in h) > sum(c // 4 == 2 for c in h)]
    ranks = [len({c % 4 for c in h}) for h in hands]
    return _answers("math_draw", "A deck has 3 suits A,B,C, each with ranks 1 to 4 once. A uniformly random unordered "
                    "five-card hand is known to include every suit and have strictly more A cards than C cards. Give "
                    "(1) the number of hands satisfying the evidence, (2) how many of those have exactly three "
                    "distinct ranks, (3) the conditional probability of having exactly one pair of same-rank cards and "
                    "three other cards all of different ranks from each other and the pair, as a reduced \"a/b\" "
                    "string.", [len(hands), ranks.count(3), str(Fraction(ranks.count(4), len(hands)))])


JOBS = {"A": (0, 3, 5), "B": (1, 4, 6), "C": (3, 5, 4), "D": (4, 7, 8), "E": (5, 8, 7), "F": (7, 9, 4),
        "G": (8, 11, 6), "H": (9, 12, 5), "I": (0, 5, 9), "J": (5, 9, 10), "K": (9, 11, 4)}


def _intervals() -> Problem:
    def best(gap):
        plans = []
        for size in range(1, 6):
            for names in combinations(JOBS, size):
                order = sorted(JOBS[name] for name in names)
                if all(a[1] + gap <= b[0] for a, b in zip(order, order[1:])):
                    plans.append((sum(job[2] for job in order), "".join(names)))
        top = max(plans)[0]
        winners = [names for reward, names in plans if reward == top]
        return [top, len(winners), min(winners)]

    return _answers("math_intervals", "Select non-overlapping jobs on a single worker. Each entry is [start,end,reward], "
                    "and jobs are half-open. " + json.dumps(JOBS) + ". For no required gap, then for a mandatory idle "
                    "gap of at least one time unit between jobs, report maximum total reward, number of distinct "
                    "optimal job subsets, and lexicographically smallest optimal subset encoded as a string of its "
                    "letters sorted alphabetically. Return a flat six-element array.", best(0) + best(1))


def _orbits() -> Problem:
    rings = [ring for ring in map("".join, product("01", repeat=12))
             if ring.count("1") == 5 and "111" not in ring + ring]

    def smallest(ring, mirrored):
        return min(way[i:] + way[:i] for way in ([ring, ring[::-1]] if mirrored else [ring]) for i in range(12))

    return _answers("math_orbits", "Place exactly five 1s on a ring of 12 binary cells. Cyclic runs of three or more 1s "
                    "are forbidden, including across the boundary. Count configurations with (1) numbered cells, (2) "
                    "rotations identified, (3) rotations and reflections identified. Cells may be adjacent.",
                    [len(rings), *(len({smallest(ring, mirrored) for ring in rings}) for mirrored in (False, True))])


# -- logic and wording -------------------------------------------------------


def _claims(case_id: str, facts: str, worlds: list, claims: list) -> Problem:
    """Label each claim by whether it holds in every, no or only some worlds that fit the facts."""
    labels = {(True,): "E", (False,): "C"}
    key = [labels.get(tuple({bool(claim(*world)) for world in worlds}), "U") for claim in claims]
    return _answers(case_id, "Using only the facts, label each numbered claim E if necessarily true, C if necessarily "
                    "false, U if both are possible. Use one string per claim. " + facts, key)


def _waivers() -> Problem:
    return _claims(
        "sem_waivers", "There is one release. It ships if and only if it has approval and either completed review or "
        "received a waiver (or both). Every waiver requires a signature. A signature alone imposes no requirements. "
        "The release did not ship. Exactly one of approval and signature is present. (1) It received no waiver. (2) If "
        "it had approval then it did not complete review. (3) It completed review but lacked a signature. (4) It "
        "completed review and received a waiver. (5) If it completed review, it had a signature. (6) It lacked "
        "approval.",
        [(approval, review, waiver, signature) for approval, review, waiver, signature in bits(4)
         if not (approval and (review or waiver)) and (signature or not waiver) and approval != signature],
        [lambda a, r, w, s: not w, lambda a, r, w, s: not a or not r, lambda a, r, w, s: r and not s,
         lambda a, r, w, s: r and w, lambda a, r, w, s: not r or s, lambda a, r, w, s: not a])


def _witness() -> Problem:
    """a to d: speaks Spanish. ma to mc: mentors. D never mentors."""
    return _claims(
        "sem_witness", "Exactly four people A,B,C,D work here. Each knows exactly one of Spanish and Dutch. Exactly two "
        "speak Spanish. A and B speak different languages. Each person is either a mentor or not. Any Dutch speaker "
        "other than D must be a mentor. D is not a mentor. At least one Spanish speaker mentors. C mentors only if B "
        "does not. (1) B speaks Spanish. (2) A mentors. (3) D speaks Dutch. (4) C and D speak the same language. (5) "
        "Both Spanish speakers mentor. (6) Exactly two people mentor.",
        [(a, b, c, d, ma, mb, mc) for a, b, c, d, ma, mb, mc in bits(7)
         if a + b + c + d == 2 and a != b and (a or ma) and (b or mb) and (c or mc)
         and a * ma + b * mb + c * mc > 0 and not (mc and mb)],
        [lambda a, b, c, d, ma, mb, mc: b, lambda a, b, c, d, ma, mb, mc: ma,
         lambda a, b, c, d, ma, mb, mc: not d, lambda a, b, c, d, ma, mb, mc: c == d,
         lambda a, b, c, d, ma, mb, mc: a * ma + b * mb + c * mc == 2,
         lambda a, b, c, d, ma, mb, mc: ma + mb + mc == 2])


def _timeline() -> Problem:
    return _claims(
        "sem_timeline", "Six distinct events A through F occur one at a time. B occurs after A but before E. Exactly one "
        "event intervenes between D and F, in either order. C immediately precedes either A or D. F is later than B. E "
        "is not last. (1) D precedes E. (2) C precedes B. (3) F is last. (4) E immediately follows B. (5) A is first. "
        "(6) Either C or A is first.",
        [(a, b, c, d, e, f) for a, b, c, d, e, f in permutations(range(6))
         if a < b < e and abs(d - f) == 2 and c + 1 in (a, d) and f > b and e < 5],
        [lambda a, b, c, d, e, f: d < e, lambda a, b, c, d, e, f: c < b, lambda a, b, c, d, e, f: f == 5,
         lambda a, b, c, d, e, f: e == b + 1, lambda a, b, c, d, e, f: a == 0,
         lambda a, b, c, d, e, f: min(a, c) == 0])


def _reports() -> Problem:
    """failed: the broken sensor. r1 to r4: whether each report is true."""
    return _claims(
        "sem_reports", "Exactly one of four sensors A B C D failed. Four reports make claims about this same failure. R1 "
        "says neither A nor D failed. R2 says if C failed then R1 is false. R3 says B failed or R2 is true "
        "(inclusive). R4 says exactly one of R1 and R3 is true. Exactly two reports are true. (1) C failed. (2) R1 is "
        "true. (3) R3 is true. (4) Either A or D failed. (5) R2 and R4 agree. (6) B failed.",
        [(failed, r1, r2, r3, r4) for failed in "ABCD" for r1, r2, r3, r4 in bits(4)
         if r1 == (failed not in "AD") and r2 == (failed != "C" or not r1) and r3 == (failed == "B" or r2)
         and r4 == (r1 != r3) and r1 + r2 + r3 + r4 == 2],
        [lambda failed, r1, r2, r3, r4: failed == "C", lambda failed, r1, r2, r3, r4: r1,
         lambda failed, r1, r2, r3, r4: r3, lambda failed, r1, r2, r3, r4: failed in "AD",
         lambda failed, r1, r2, r3, r4: r2 == r4, lambda failed, r1, r2, r3, r4: failed == "B"])


# -- state machines ----------------------------------------------------------


def _machine(name: str, text: str, limit: int) -> Problem:
    return Problem("code_" + name, "code", "Implement a deterministic finite state machine on binary strings, including "
                   f"empty. {text} Use at most {limit} states numbered from 0, with initial state 0. Return only a JSON "
                   "array of rows in state number order. Row i is [next_state_on_0,next_state_on_1,accept] where accept "
                   "is integer 1 if i is accepting, else integer 0. No code or prose.", limit)


def _count_101(state, bit):
    odd, tail = state
    seen = tail + str(bit)
    return odd ^ seen.endswith("101"), seen[-2:]


def _divisible(state, bit):
    if state is None or state[1] and bit:
        return None  # two 1s in a row can never recover
    return (state[0] * 2 + bit) % 3, bit


def _race(state, bit):
    if state in ("won", "lost"):
        return state
    seen = state + str(bit)
    return "won" if seen.endswith("011") else "lost" if seen.endswith("110") else seen[-2:]


# Reference machines: start state, step and whether a state accepts.
REFERENCE = {
    "code_overlap": ((False, ""), _count_101, lambda state: state[0]),
    "code_mod": ((0, 0), _divisible, lambda state: state is not None and state[0] == 0),
    "code_race": ("", _race, lambda state: state == "won"),
}


@cache
def problems() -> tuple[Problem, ...]:
    return (
        _paths(), _draw(), _intervals(), _orbits(), _waivers(), _witness(), _timeline(), _reports(),
        _machine("overlap", "Accept if and only if the number of occurrences of substring 101 is odd. Count overlapping "
                 "occurrences.", 6),
        _machine("mod", "Read the bits most significant first, allowing leading zeros. Accept if and only if the value is "
                 "divisible by 3 and no two 1s are adjacent. Empty has value 0.", 7),
        _machine("race", "Accept if and only if substring 011 occurs strictly before the first occurrence of 110. A string "
                 "with 011 but no 110 is accepted. If neither occurs reject. Once decided the result cannot change.", 7),
    )


# -- grading -----------------------------------------------------------------


def _is_table(rows: list, limit: int) -> bool:
    size = len(rows)
    return 1 <= size <= limit and all(
        isinstance(row, list) and len(row) == 3 and all(type(value) is int for value in row)
        and 0 <= row[0] < size and 0 <= row[1] < size and row[2] in (0, 1) for row in rows)


def _counterexample(rows: list, case_id: str) -> str | None:
    """The shortest string the table gets wrong, walking both machines together."""
    start, step, accepts = REFERENCE[case_id]
    queue, seen = deque([(0, start, "")]), set()
    while queue:
        row, state, text = queue.popleft()
        if (row, state) in seen:
            continue
        seen.add((row, state))
        if rows[row][2] != accepts(state):
            return text or "the empty string"
        queue.extend((rows[row][bit], step(state, bit), text + str(bit)) for bit in (0, 1))
    return None


def grade(problem: Problem, text: str) -> tuple[bool, bool, str]:
    """Whether the answer is right, whether it was the bare array, and why."""
    raw = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
    try:
        answer = json.loads(fence[1] if fence else raw)
    except ValueError:
        return False, False, "invalid JSON"
    if not isinstance(answer, list):
        return False, False, "not array"
    bare = not fence
    if problem.group != "code":
        # A number given as a string is wrong, and so is True for 1.
        right = [got == want and type(got) is type(want) for got, want in zip(answer, problem.key)]
        return len(answer) == len(problem.key) and all(right), bare, f"{sum(right)}/{len(problem.key)}"
    if not _is_table(answer, problem.key):
        return False, bare, "invalid table or state count"
    if wrong := _counterexample(answer, problem.case_id):
        return False, bare, f"counterexample: {wrong}"
    return True, bare, f"equivalent, {len(answer)} states"
