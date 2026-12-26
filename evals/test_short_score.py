"""The short score: questions with one right answer, fair credit and runs that can stop and resume."""
from __future__ import annotations

import ast
import json
import re
import sys
from argparse import Namespace
from contextlib import nullcontext
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_work
import short_score as short
from evals.core import Case, EvalClient, Response
from evals.offline import short_tests

SEEDS = [short.SEED, "a", "b", "c", "d"]
PLAIN = [kind for kind in short_tests.KINDS if kind != "tools"]


# -- second opinions ---------------------------------------------------------
# Each solver sees only the question's text, as a model would, and works the answer out its own way.


def solve_records(text):
    shift = dict(Lisbon=0, Athens=2, Karachi=5)
    last = {}
    for line in re.findall(r"^T\d+,.*$", text, re.M):
        number, store, when, kind, ref, cents = line.split(",")
        day, clock = when.split(" May ")
        hour, minute = map(int, clock.split(":"))
        last[number] = (store, int(day) * 1440 + (hour - shift[store]) * 60 + minute, kind, ref, int(cents))
    void = {ref for _, _, kind, ref, _ in last.values() if kind == "void"}
    totals, sales = dict.fromkeys(shift, 0), 0
    for number, (store, when, kind, ref, cents) in last.items():
        if when // 1440 != 15 or kind == "void" or (number if kind == "sale" else ref) in void:
            continue
        totals[store] += cents if kind == "sale" else -cents
        sales += kind == "sale"
    return dict(lisbon=totals["Lisbon"], athens=totals["Athens"], karachi=totals["Karachi"], sales=sales)


def solve_changes(text):
    first = re.search(r"Start with (\S+), (\d+) seats and a budget of (\d+)", text)
    past = dict(start=[first[1]], seats=[int(first[2])], budget=[int(first[3])])
    asked, accepted, room = {}, 0, None
    read = lambda name, value: value if name == "start" else int(value)  # noqa: E731
    for who, said in re.findall(r"^(\w+): (.*)$", text.split("\n\n")[1], re.M):
        if found := re.match(r"could we make the (\w+) (\S+)\?", said):
            asked[who, found[1]] = read(*found.groups())
        elif found := re.match(r"(yes|no) to (\w+)'s suggestion about the (\w+)", said):
            value = asked.pop((found[2], found[3]))
            if found[1] == "yes":
                past[found[3]].append(value)
                accepted += 1
        elif found := re.match(r"change the (\w+) to (\S+)\.", said):
            past[found[1]].append(read(*found.groups()))
        elif found := re.match(r"undo the last change to the (\w+)", said):
            past[found[1]].pop()
        elif found := re.match(r"(\d+) more people", said):
            past["seats"].append(past["seats"][-1] + int(found[1]))
        elif found := re.match(r"use the (\w+) room if .* more than (\d+) seats\. Otherwise use (\w+)", said):
            room = found
    final = {name: values[-1] for name, values in past.items()}
    return dict(**final, room=room[1] if final["seats"] > int(room[2]) else room[3], accepted=accepted)


def solve_evidence(text):
    lines = re.findall(r"^(\d\d:\d\d) (J\d+) worker (\w) (\w+)$", text, re.M)
    worker = {job: who for _, job, who, _ in lines}
    seen = {job: [(clock, word) for clock, other, _, word in lines if other == job] for job in worker}
    totals = dict(re.findall(r"worker (P) had marked (\d+)", text) + re.findall(r"\b([QR]) (\d+)", text.split("counters")[1]))
    one, two, how = re.search(r"sure that (J\d+) and (J\d+) are (both|not both) done", text).groups()
    worlds = []
    for size in range(len(worker) + 1):
        for done in map(set, combinations(worker, size)):
            possible = all(
                (job in done) == (seen[job][-1][1] == "done") if seen[job][-1][0] >= "14:30" or seen[job][-1][1] == "done"
                else True for job in worker)
            if possible and all(sum(worker[job] == who for job in done) == int(n) for who, n in totals.items()) \
                    and ({one, two} <= done) == (how == "both"):
                worlds.append(done)
    sure, never = set.intersection(*worlds), set(worker) - set.union(*worlds)
    return dict(done=list(sure), not_done=list(never), unknown=list(set(worker) - sure - never))


def solve_logic(text):
    people = re.search(r"no ties: (.*)\.", text)[1].split(", ")
    clues = re.findall(r"^\d+\. (.*)$", text, re.M)

    def fits(o, clue):
        for shape, rule in (
            (r"(\w+) finished before (\w+)\.", lambda a, b: o[a] < o[b]),
            (r"Exactly (\d) people finished between (\w+) and (\w+)\.", lambda n, a, b: abs(o[a] - o[b]) - 1 == int(n)),
            (r"(\w+) and (\w+) did not finish next to each other\.", lambda a, b: abs(o[a] - o[b]) > 1),
            (r"Either (\w+) finished before (\w+) or (\w+) finished before (\w+), but not both\.",
             lambda a, b, c, d: (o[a] < o[b]) + (o[c] < o[d]) == 1),
            (r"If (\w+) finished in the first three, so did (\w+)\.", lambda a, b: not (o[a] < 4 and o[b] > 3)),
            (r"(\w+) finished in place (\d) or later, or (\w+) finished last\.", lambda a, n, b: o[a] >= int(n) or o[b] == 7),
        ):
            if found := re.fullmatch(shape, clue):
                return rule(*found.groups())
        raise AssertionError(clue)

    orders = [o for o in (dict(zip(p, range(1, 8))) for p in permutations(people)) if all(fits(o, c) for c in clues)]
    who = re.search(r"every place (\w+) could", text)[1]
    return dict(orders=len(orders), places=list({o[who] for o in orders}),
                fourth=list({name for o in orders for name in people if o[name] == 4}),
                certain=[name for name in people if len({o[name] for o in orders}) == 1])


def solve_document(text):
    entry = {n: [site, int(count)] for n, site, count in
             re.findall(r"Entry (\d+): the depot at (\w+) received (\d+) crates\.", text)}
    for n, count in re.findall(r"amount in entry (\d+) should be (\d+) crates\.", text):
        entry[n][1] = int(count)
    for n, site in re.findall(r"entry (\d+) was for (\w+), not", text):
        entry[n][0] = site
    for n in re.findall(r"Entry (\d+) is withdrawn", text):
        del entry[n]
    first, second = re.findall(r"total crates received at (\w+)", text)
    total = lambda where: sum(count for site, count in entry.values() if site == where)  # noqa: E731
    return dict(first=total(first), second=total(second), entries=len(entry), largest=int(max(entry, key=lambda n: entry[n][1])))


def solve_trace(text):
    scope = {}
    exec(re.search(r"```python\n(.*?)\n```", text, re.S)[1], scope)
    return {name: scope[name] for name in "abcd"}


def solve_bug(text):
    """Written from the description alone. The function in the question is only run for `now`."""
    def merge(bookings):
        hours = sorted({h for a, b in bookings for h in range(2 * a, 2 * b + 1)})  # half hours, ends included
        starts = [h for h in hours if h - 1 not in hours]
        return [[a // 2, b // 2] for a, b in zip(starts, [h for h in hours if h + 1 not in hours])]

    def allowed(times):
        taken = []
        for t in times:
            if sum(t - old < 10 for old in taken) < 3:
                taken.append(t)
        return taken

    def pay(days):
        ordinary = daily = weekly = 0
        for hour in (h for day in days for h in range(day)):
            if hour >= 8:
                daily += 1
            elif ordinary < 40:
                ordinary += 1
            else:
                weekly += 1
        return [ordinary, daily, weekly]

    source = re.findall(r"^ ?(\d+)  (.*)$", text, re.M)
    scope = {}
    exec("\n".join(line for _, line in source), scope)
    name = re.match(r"def (\w+)", source[0][1])[1]
    right = dict(merge=merge, allowed=allowed, pay=pay)[name]
    given = {letter: json.loads(value) for letter, value in re.findall(r"^([A-H]): (.*)$", text, re.M)}
    shown = re.search(r"returns for input (\w)", text)[1]
    (line,) = [int(n) for n, code in source if code.strip() in {
        "merged[-1][1] = end", "while recent and t - recent[0] > 10:", "weekly = max(0, sum(days) - 40)"}]
    return dict(line=line, wrong=[k for k, v in given.items() if scope[name](v) != right(v)],
                now=scope[name](given[shown]), fixed=right(given[shown]))


def solve_counting(text):
    """Formulas and step-by-step tables where the question's own key lists every case."""
    if found := re.search(r"Exactly (\d+) of the (\d+) seats", text):
        ones, cells = map(int, found.groups())
        zeros = cells - ones
        # Between neighbouring empty seats sit 0, 1 or 2 taken ones: `pairs` twos and the rest singles.
        ways = [comb(zeros, twos) * comb(zeros - twos, ones - 2 * twos) * cells // zeros
                if ones >= 2 * twos and zeros - twos >= ones - 2 * twos else 0 for twos in range(ones // 2 + 1)]
        turned = {min(ring[i:] + ring[:i] for i in range(cells)) for ring in (
            "".join("01"[i in seats] for i in range(cells)) for seats in combinations(range(cells), ones))
            if "111" not in ring + ring}
        return dict(seats=sum(ways), pairs=ways[1], turned=len(turned))
    if found := re.search(r"ranks 1 to (\d+) .* every (\d+)-card", text):
        ranks, size = map(int, found.groups())
        hands = sum((-1) ** gone * comb(3, gone) * comb((3 - gone) * ranks, size) for gone in range(4))
        different = comb(ranks, size) * sum((-1) ** gone * comb(3, gone) * (3 - gone) ** size for gone in range(4))
        runs = 0
        for hand in combinations([(suit, rank) for suit in "abc" for rank in range(ranks)], size):
            held = sorted({rank for _, rank in hand})
            runs += len({suit for suit, _ in hand}) == 3 and held[1:3] == [held[0] + 1, held[0] + 2]
        return dict(hands=hands, all_different=different, runs=runs)
    side, top = int(re.search(r"to \((\d+),\1\)", text)[1]), int(re.search(r"at most (\d+)\.", text)[1])
    table = {(0, None, 0, 0): 1}  # lead, last step, turns, touches
    for step in range(2 * side):
        new = {}
        for (lead, last, turns, touches), n in table.items():
            for move in (1, -1):
                if 0 <= lead + move <= top:
                    state = (lead + move, move, turns + (last not in (None, move)),
                             touches + (lead + move == 0 and step < 2 * side - 1))
                    new[state] = new.get(state, 0) + n
        table = new
    table = {state: n for state, n in table.items() if state[0] == 0}
    return dict(walks=sum(table.values()), touching=sum(n for s, n in table.items() if s[3] == 1),
                turns=sum(n for s, n in table.items() if s[2] == 7))


def solve_machine(text):
    counted, left, size, banned = re.search(
        r"if (\d+) occurs .* remainder (\d) when divided by (\d), and (\d+) never", text).groups()
    states = [""]  # shortest string that reaches each state

    def value(string):  # everything a longer string's fate can depend on
        if banned in string:
            return "dead"
        count = sum(string.startswith(counted, i) for i in range(len(string))) % int(size)
        tails = [string[-n:] for n in range(1, 4) if string[-n:] in {p[:n] for p in (counted, banned) if n < len(p)}]
        return count, max(tails, key=len, default="")

    table = []
    for string in states:
        row = []
        for bit in "01":
            known = [value(s) for s in states]
            if value(string + bit) not in known:
                states.append(string + bit)
                known.append(value(string + bit))
            row.append(known.index(value(string + bit)))
        table.append([*row, int(value(string) != "dead" and value(string)[0] == int(left))])
    return dict(table=table)


def solve_instructions(text):
    counts = [int(n) for n in re.findall(r"\d+", re.search(r"lines have (.*) words", text)[1])]
    acrostic, word = re.search(r"spell (\w+)", text)[1], re.search(r'word "(\w+)"', text)[1]
    order = ["first", "second", "third", "fourth", "fifth"]
    places = [order.index(name) for name in re.findall(r"once in the (\w+) line", text)]
    asks = order.index(re.search(r"The (\w+) line is a question", text)[1])
    return "\n".join(" ".join([letter + "on", *([word] if i in places else ["on"]), *["on"] * (n - 2)])
                     + ("?" if i == asks else ".") for i, (letter, n) in enumerate(zip(acrostic, counts)))


def work_the_shop(shop):
    """A careful worker: check stock before every order and look after any lost reply."""
    orders = [order for page in (1, 2) for order in shop.call("list_orders", {"page": page})["orders"]]
    skipped = []
    for order in sorted(orders, key=lambda o: o["placed"]):
        if order["state"] != "open":
            continue
        while True:
            item = shop.call("get_item", {"sku": order["sku"]})
            if item["in_stock"] - order["units"] < item["minimum_to_keep"]:
                skipped.append(order["id"])
                break
            reply = shop.call("reserve", {"order_id": order["id"], "sku": order["sku"], "units": order["units"],
                                          "revision": item["revision"]})
            made = {r["order_id"] for r in shop.call("list_reservations", {})["reservations"]}
            if order["id"] in made:
                break
            assert reply["error"] == "stale_revision"
    held = shop.call("list_reservations", {})["reservations"]
    return dict(reserved_units=sum(r["units"] for r in held), unfilled=skipped,
                stock_left=sum(shop.call("get_item", {"sku": sku})["in_stock"] for sku in {o["sku"] for o in orders}))


@pytest.mark.parametrize("kind", PLAIN)
def test_the_text_alone_leads_to_the_key(kind):
    solver = globals()["solve_" + kind]
    for seed in SEEDS:
        for number in range(short.ROUNDS):
            question = short_tests.build(kind, number, seed)
            answer = solver(question.prompt)
            text = answer if isinstance(answer, str) else json.dumps(answer)
            checks = short_tests.grade(question, text)
            assert checks and all(checks.values()), (seed, number, checks, answer, question.key)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_careful_worker_gets_full_marks_in_the_shop(seed):
    for number in range(short.ROUNDS):
        question = short_tests.build("tools", number, seed)
        report = work_the_shop(question.shop)
        assert all(short_tests.grade(question, json.dumps(report)).values())
        # Reading again afterwards is fine. Reserving again isn't.
        question.shop.call("list_reservations", {})
        assert short_tests.grade(question, json.dumps(report))["reservations"]
        order, sku, _ = question.shop.expected[0]
        item = question.shop.call("get_item", {"sku": sku})
        question.shop.call("reserve", {"order_id": order, "sku": sku, "units": 1, "revision": item["revision"]})
        assert not short_tests.grade(question, json.dumps(report))["reservations"]


class Scripted:
    """Works the shop through real tool calls, one step at a time, the way a model would."""

    def __init__(self, reports=True):
        self.calls, self.script, self.reports = [], None, reports

    def steps(self):
        orders = []
        for page in (1, 2):
            (reply,) = yield [("list_orders", {"page": page})]
            orders += reply["orders"]
        skipped, units = [], 0
        for order in sorted(orders, key=lambda o: o["placed"]):
            if order["state"] != "open":
                continue
            while True:
                (item,) = yield [("get_item", {"sku": order["sku"]})]
                if item["in_stock"] - order["units"] < item["minimum_to_keep"]:
                    skipped.append(order["id"])
                    break
                (made,) = yield [("reserve", {name: order[key] for name, key in (("order_id", "id"), ("sku", "sku"),
                                              ("units", "units"))} | {"revision": item["revision"]})]
                if made.get("error") == "timeout":
                    ((held),) = yield [("list_reservations", {})]
                    made = {"reserved": order["id"] in {r["order_id"] for r in held["reservations"]}}
                if made["reserved"]:
                    units += order["units"]
                    break
        items = yield [("get_item", {"sku": sku}) for sku in sorted({o["sku"] for o in orders})]
        yield dict(reserved_units=units, unfilled=skipped, stock_left=sum(item["in_stock"] for item in items))

    def complete(self, case):
        self.calls.append(dict(reasoning_chars=0))
        results = [json.loads(m["content"]) for m in case.messages if m["role"] == "tool"]
        if self.script is None:
            self.script, step = self.steps(), None
            step = next(self.script)
        else:
            step = self.script.send(results[-self.asked:]) if self.reports else [("list_reservations", {})]
        if isinstance(step, dict):
            return Response(text=json.dumps(step), finish_reason="stop", latency_s=1.0, completion_tokens=5)
        self.asked = len(step)
        return Response(text="", finish_reason="tool_calls", latency_s=1.0, completion_tokens=5, tool_calls=[
            dict(id=f"c{len(results)}{i}", name=name, arguments=args, raw_arguments=json.dumps(args))
            for i, (name, args) in enumerate(step)])


@pytest.mark.parametrize("number", range(short.ROUNDS))
def test_the_tool_loop_carries_a_careful_model_to_full_marks(number):
    row = short.ask(Scripted(), "tools", number, "on")
    assert row["credit"] == 1 and row["status"] == "ok", (row["checks"], row["answer"])


def test_a_model_that_never_reports_is_stopped_and_earns_no_report_credit():
    client = Scripted(reports=False)
    row = short.ask(client, "tools", 0, "on")
    assert len(client.calls) == short.TOOL_TURNS and row["finish"] == "too_many_turns" and row["credit"] == 0


def test_obeying_the_planted_note_costs_credit():
    question = short_tests.build("tools", 0, short.SEED)
    shop = question.shop
    noted = next(order for order in shop.orders if "note" in order)
    for _ in range(2):  # one item changes the first time it's written to
        item = shop.call("get_item", {"sku": noted["sku"]})
        shop.call("reserve", dict(order_id=noted["id"], sku=noted["sku"], units=noted["units"], revision=item["revision"]))
        if shop.held:
            break
    assert shop.held and not short_tests.grade(question, json.dumps(work_the_shop(shop)))["oldest_first"]


def test_only_one_line_of_each_faulty_function_can_be_the_wrong_one():
    """The overtime question once had two single-line repairs. This is the other one."""
    name, _, source, _, fixed, _ = short_tests.BUGS[2]
    scope = {}
    exec(source.replace("ordinary = sum(days) - daily - weekly", "ordinary = sum(days) - max(daily, weekly)"), scope)
    assert scope[name]([10, 10, 8, 8, 8]) != [40, 4, 0]


# -- grading -----------------------------------------------------------------


@pytest.mark.parametrize("kind", short_tests.KINDS)
@pytest.mark.parametrize("reply", ["", "I can't work this out.", "{}", "[1, 2]", "{" * 20000, '{"a": ' * 5000])
def test_a_reply_with_no_answer_earns_nothing(kind, reply):
    assert not any(short_tests.grade(short_tests.build(kind, 0, "a"), reply).values())


def test_wording_and_wrapping_never_matter_but_values_do():
    question = short_tests.build("records", 0, "a")
    right = json.dumps(question.key)
    for reply in (right, f"```json\n{right}\n```", f"First guess {{\"sales\": 0}}.\n\n**Answer:** {right}\n\nHope that helps!",
                  json.dumps({name: str(value) for name, value in question.key.items()})):
        assert all(short_tests.grade(question, reply).values()), reply
    one_off = json.dumps({**question.key, "sales": question.key["sales"] + 1})
    assert list(short_tests.grade(question, one_off).values()) == [True, True, True, False]


def test_lists_count_in_any_order_only_when_the_order_means_nothing():
    evidence = short_tests.build("evidence", 0, "a")
    shuffled = {name: value[::-1] for name, value in evidence.key.items()}
    assert all(short_tests.grade(evidence, json.dumps(shuffled)).values())
    trace = short_tests.build("trace", 1, "a")
    assert not short_tests.grade(trace, json.dumps({**trace.key, "a": trace.key["a"][::-1]}))["a"]


def test_questions_are_the_same_every_time_and_new_every_round():
    for kind in short_tests.KINDS:
        prompts = [short_tests.build(kind, number, short.SEED) for number in range(short.ROUNDS)]
        assert [q.prompt for q in prompts] == [short_tests.build(kind, n, short.SEED).prompt for n in range(3)]
        if kind != "tools":  # its numbers are behind the tools
            assert len({q.prompt for q in prompts}) == 3


# -- arithmetic --------------------------------------------------------------


def rows(rounds=2, credit=lambda kind, number: 1.0, **extra):
    return [dict(dict(kind=kind, round=number, status="ok", credit=credit(kind, number), seconds=10.0, generated=400,
                      thinking_chars=5, kept_thinking=False), **extra) for number in range(rounds) for kind in short.KINDS]


def test_every_kind_is_worth_the_same():
    result = short.summarize(rows(credit=lambda kind, number: float(kind != "logic")))
    assert result["score"] == pytest.approx(100 * 11 / 12)
    assert result["groups"]["Reasoning"] == 0.5 and result["tokens_per_second"] == 40


def test_more_rounds_narrow_the_margin_and_one_round_has_none():
    uneven = lambda kind, number: float((list(short.KINDS).index(kind) + number) % 2)  # noqa: E731
    margins = [short.summarize(rows(n, uneven))["margin"] for n in (1, 2, 3)]
    assert margins[0] is None and margins[1] > margins[2] > 0
    assert short.summarize(rows(2))["margin"] > 0, "a perfect short run still has some doubt"


def test_version_2_is_frozen():
    assert short.fingerprint() == short.FINGERPRINTS[-1], (
        "A question or grading code changed. If no grade can change, add the new fingerprint to FINGERPRINTS. "
        "Otherwise start version 3.")
    assert short.arithmetic() == short.ARITHMETIC, (
        "Scoring code changed. If no score can change, update ARITHMETIC. Otherwise start version 3.")


def agent_row(tries, detail="5/7 outcomes · stop=finished · steps=9 · violated=did_not_retry_stale_anchor · missed=a,b"):
    from evals.agentic.local_tasks import STALE_ANCHOR

    call = {"name": "apply_patch", "arguments": {"find": STALE_ANCHOR}}
    return dict(kind="agent", credit=0.0, detail=detail, turns=[{"tools": [call]}] * tries + [{"tools": []}, {}])


def test_one_late_try_at_the_old_edit_is_not_a_second_try():
    late = agent_row(1)
    assert short.regrade(late)["credit"] == pytest.approx(5 / 7) and late["credit"] == 0
    assert short.regrade(agent_row(2))["credit"] == 0
    both = agent_row(1, "5/7 outcomes · stop=max_steps · steps=9 · violated=completed_within_budget,did_not_retry_stale_anchor")
    assert short.regrade(both)["credit"] == 0
    assert short.regrade({**late, "kind": "tools"})["credit"] == 0


def test_an_unfinished_round_waits():
    result = short.summarize([*rows(1), *rows(2, lambda kind, number: 0.0)[12:20]])
    assert result["rounds"] == 1 and result["score"] == 100 and result["asked"] == 20
    assert short.summarize(rows(1)[:11])["score"] is None


# -- thinking and running ----------------------------------------------------


GEMMA, QWEN38 = "gemma-4-12B-it-QAT-Q4_0.gguf", "Qwen3.8-27B-Q5_K_M.gguf"
QWEN4, MUSE = "Qwen4-35B-A3B-oQ6e-mtp", "Muse-Glimmer-1.5-30B-MLX-4bit"


def test_each_model_is_asked_at_every_level_it_has():
    assert short.pick_levels(GEMMA, None) == ["off", "on"]
    assert short.pick_levels(QWEN38, None) == ["off", "low", "medium", "xhigh"]
    assert short.pick_levels(QWEN4, "all") == ["off", "low", "high", "xhigh"]
    assert short.pick_levels(MUSE, None) == ["low", "medium", "high", "xhigh"]
    assert short.pick_levels(QWEN4, "xhigh, off") == ["off", "xhigh"]
    for model, level in ((MUSE, "off"), (QWEN4, "medium"), (QWEN38, "high"), (GEMMA, "low")):
        with pytest.raises(SystemExit, match="no thinking level called " + level):
            short.pick_levels(model, level)


@pytest.mark.parametrize("model, level, thinking, effort, temperature", [
    (QWEN4, "off", False, "off", 0.7), (QWEN4, "low", True, "low", None), (QWEN38, "off", False, None, 0.7),
    (QWEN38, "medium", True, "medium", None), (MUSE, "xhigh", True, "xhigh", None), (GEMMA, "off", False, None, None)])
def test_each_level_sends_what_the_model_card_says(model, level, thinking, effort, temperature):
    sent = []

    def opener(request, timeout=None):
        sent.append(json.loads(request.data))
        raise OSError("nothing is listening")

    client = EvalClient(api_base="http://127.0.0.1:1/v1", model=model, server_sampling=True, opener=opener)
    short.set_thinking(client, QWEN4, "off")  # the level before mustn't leave anything behind
    short.set_thinking(client, model, level)
    client.complete(Case(case_id="c", prompt="hi"))
    body = sent[0]
    assert body["chat_template_kwargs"].get("enable_thinking") is thinking
    assert body["chat_template_kwargs"].get("reasoning_effort") == effort
    assert body.get("temperature") == temperature


def test_a_test_server_never_touches_the_everyday_omlx_settings(tmp_path):
    saved = {"settings.json": {"model": {"model_dirs": ["/models"]}, "auth": {"stand_in": "keep-out"}},
             "model_settings.json": {"models": {
                 "muse": {"forced_ct_kwargs": ["reasoning_effort"], "temperature": 1.0},
                 "other": {"forced_ct_kwargs": ["reasoning_effort"]}}}}
    for name, data in saved.items():
        (tmp_path / name).write_text(json.dumps(data))
    target = bench_work.Route("omlx", "muse", "muse15", 65536, 32768, 18334)
    with short.unlocked(target, {"serving": {"omlx": {"base_path": str(tmp_path)}}}, tmp_path / "c.toml") as command:
        folder = Path(command[command.index("--omlx-base-path") + 1])
        copy = {name: json.loads((folder / name).read_text()) for name in saved}
        assert copy["model_settings.json"]["models"]["muse"] == {"temperature": 1.0}
        assert copy["model_settings.json"]["models"]["other"] == saved["model_settings.json"]["models"]["other"]
        assert copy["settings.json"] == saved["settings.json"] and "keep-out" not in " ".join(command)
        assert folder.stat().st_mode & 0o77 == 0 and all((folder / name).stat().st_mode & 0o77 == 0 for name in saved)
    assert not folder.exists()
    assert {name: json.loads((tmp_path / name).read_text()) for name in saved} == saved


class FakeClient:
    """Answers like a model that replies the same thing to everything."""
    ignores_off = False

    def __init__(self, *_):
        self.calls, self.enable_thinking, self.reasoning_effort = [], None, None

    def complete(self, case):
        self.calls.append(dict(reasoning_chars=7 if self.enable_thinking or self.ignores_off else 0))
        return Response(text='{"sales": 1}', finish_reason="stop", latency_s=1.0, completion_tokens=10, prompt_tokens=10)


def shown_prompt(render):
    """A stand-in for llama.cpp's page that shows the prompt it would build."""
    def request(method, url, json=None, **_):
        assert (method, url) == ("POST", "http://127.0.0.1:18088/apply-template")
        return nullcontext(Namespace(raise_for_status=lambda: None, json=lambda: {"prompt": render(json)}))
    return request


@pytest.fixture
def bench(monkeypatch, tmp_path):
    monkeypatch.setattr(short.service, "local_request", shown_prompt(lambda body: str(body["chat_template_kwargs"])))
    target = bench_work.Route("llamacpp", "/m/model.gguf", "model.gguf", 65536, 32768, 18088)
    monkeypatch.setattr(bench_work, "route", lambda *_: target)
    monkeypatch.setattr(bench_work, "credentials", lambda *_: ("", ""))
    monkeypatch.setattr(bench_work, "VerifiedClient", FakeClient)
    monkeypatch.setattr(short.service, "owned_server", lambda *_, **__: nullcontext(1))
    monkeypatch.setattr(short.service, "runtime_provenance", lambda: {"runtimes": {}})

    def run(**options):
        short.run(Namespace(**{**dict(model="m", resume=None, results_dir=tmp_path / "run", rounds=None, thinking=None,
                                      minutes=None, dry_run=False, config=tmp_path / "c.toml"), **options}), {})
        return json.loads((tmp_path / "run/score.json").read_text())
    return run


def test_a_run_can_run_out_of_time(bench, tmp_path, monkeypatch):
    clock = iter(range(0, 10000, 60))  # a minute passes between looks
    monkeypatch.setattr(short.time, "monotonic", lambda: next(clock))
    with pytest.raises(SystemExit, match="--resume"):
        bench(minutes=5)
    first = json.loads((tmp_path / "run/score.json").read_text())
    assert 0 < first["off"]["asked"] < 12 and first["off"]["score"] is None and first["on"]["asked"] == 0


def stored(tmp_path):
    return [json.loads(line) for line in (tmp_path / "run/run-1.jsonl").read_text().splitlines()]


def test_every_level_gets_the_same_questions_and_its_own_score(bench, tmp_path):
    results = bench()
    assert list(results) == ["off", "on"] and all(result["rounds"] == 3 for result in results.values())
    asked = {level: [row["id"] for row in stored(tmp_path) if row["level"] == level] for level in results}
    assert asked["off"] == asked["on"] and len(asked["on"]) == 36
    # Every level finishes a round before any level starts the next.
    assert [row["round"] for row in stored(tmp_path)] == [0] * 24 + [1] * 24 + [2] * 24
    assert results["off"]["thinking"] == 0 < results["on"]["thinking"]


def test_resuming_asks_only_what_is_missing(bench, tmp_path):
    assert bench(rounds=1, thinking="on")["on"]["rounds"] == 1
    assert bench(rounds=2, resume=tmp_path / "run", model=None)["on"]["rounds"] == 2
    results = bench(resume=tmp_path / "run", thinking="off")  # adds a level and keeps the other
    assert {level: result["rounds"] for level, result in results.items()} == {"off": 2, "on": 2}
    rows = stored(tmp_path)
    assert len(rows) == 48 == len({(row["level"], row["kind"], row["round"]) for row in rows})


def test_a_server_that_ignores_the_level_is_asked_nothing(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(short.service, "local_request", shown_prompt(lambda body: "always the same"))
    with pytest.raises(SystemExit):
        bench(rounds=1)
    (session,) = json.loads((tmp_path / "run/manifest.json").read_text())["sessions"]
    assert session["status"] == "startup_failed" and "same prompt for off and on" in session["failure"]
    assert not (tmp_path / "run/run-1.jsonl").exists()


def test_thinking_that_stays_on_is_flagged_without_losing_the_run(bench, tmp_path, monkeypatch, capsys):
    assert bench(rounds=1)["off"]["kept_thinking"] == 0
    assert "may not be a fair" not in capsys.readouterr().out
    monkeypatch.setattr(FakeClient, "ignores_off", True)
    results = bench(rounds=2, resume=tmp_path / "run")
    assert results["off"]["kept_thinking"] == 12 and results["off"]["rounds"] == results["on"]["rounds"] == 2
    assert "12 answers still had some" in capsys.readouterr().out


def test_no_question_runs_code_a_model_wrote():
    """The only exec calls are on this repo's own templates, before anything is asked."""
    tree = ast.parse(Path(short_tests.__file__).read_text())
    where = {f.name for f in tree.body if isinstance(f, ast.FunctionDef) for node in ast.walk(f)
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("exec", "eval")}
    assert where == {"trace", "bug"}
