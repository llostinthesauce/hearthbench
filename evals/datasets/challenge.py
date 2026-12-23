"""Public JSON rows for the opt-in challenge suite. No dataset loaders or code execution."""

from dataclasses import dataclass
from hashlib import sha256
import json
import re

from . import fetch

SOURCES = {
    "aime": ("opencompass/AIME2025", "AIME2025-I"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "default"),
    "livecodebench_trace": ("livecodebench/execution-v2", "default"),
    "swe_patch": ("princeton-nlp/SWE-bench_Verified", "default"),
}


# Hash canonical row data so metadata or JSON spacing can change without silently
# changing questions, keys or the curated patch selection.
ROW_HASHES = {
    "aime": "68cd341d8aa4da91e3ce668ef0859779cb81b86d81369417b1a705863a146e41",
    "mmlu_pro": "88f9bd8abafd560c31e6f2f627303573f71744cbe8b126a3f3996e18916b358e",
    "livecodebench_trace": "c919127cd68430abbfdb034b5000b96c64db58128d74de54d586724d4241dfce",
    "swe_patch": "17ac4c35bbe3094c5eeaaec578ce91ad81c9e7465d8c7e054cd9a25315366a54",
}


def rows(category, allow_fetch=False):
    dataset, config = SOURCES[category]
    url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
           f"&config={config}&split=test&offset=0&length=15")
    name = f"challenge-v1-{category}.json"
    path = fetch.ensure(name, url, allow_fetch)
    payload = path.read_bytes()
    manifest = json.loads(fetch.MANIFEST.read_text())
    if manifest.get(name) != sha256(payload).hexdigest() or manifest.get(name + "::url") != url:
        raise ValueError(f"Unverified challenge cache entry: {name}")
    data = json.loads(payload)["rows"]
    if [r["row_idx"] for r in data] != list(range(15)) or any(r.get("truncated_cells") for r in data):
        raise ValueError(f"Missing or truncated rows: {category}")
    records = [r["row"] for r in data]
    if sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != ROW_HASHES[category]:
        raise ValueError(f"Challenge v1 source changed: {category}. Review the new rows before use.")
    return records


@dataclass(frozen=True)
class Question:
    category: str
    case_id: str
    prompt: str
    expected: str

    @property
    def rubric(self):
        return {"answer": self.expected}

    def grade(self, text):
        value = text.strip()
        if self.category == "livecodebench_trace":
            try:
                # Keep booleans, strings and numbers distinct.
                value = json.dumps(json.loads(value))
            except (ValueError, RecursionError):
                return {"answer": False}
        elif self.category == "aime" and re.fullmatch("[0-9]{1,3}", value):
            value = str(int(value))
        return {"answer": value == self.expected}

    def format_ok(self, text):
        return None


def question(category, index, row):
    key = f"{category}_{index}"
    if category == "aime":
        prompt = row["question"] + "\nReturn only the integer answer (0 through 999)."
        return Question(category, key, prompt, row["answer"])
    if category == "mmlu_pro":
        options = "\n".join(f"{chr(65+i)}. {item}" for i, item in enumerate(row["options"]))
        prompt = row["question"] + "\n" + options + "\nReturn only the uppercase option letter."
        return Question(category, key, prompt, row["answer"])
    if category == "livecodebench_trace":
        prompt = ("Trace this Python function mentally. Assume standard typing imports. "
                  "Return only the result of the call as JSON.\n" + row["code"] + "\n" + row["input"])
        answer = {"True": "true", "False": "false"}.get(row["output"], row["output"])
        return Question(category, key, prompt, json.dumps(json.loads(answer)))
    if category != "swe_patch":
        raise ValueError(category)
    patch = row["patch"]
    added = re.findall(r"^\+(?!\+\+)(.*)$", patch, re.M)
    added = [line for line in added if line.strip() and not line.lstrip().startswith("#")]
    if len(added) != 1:
        raise ValueError("Expected a single-line reference repair")
    masked = patch.replace("\n+" + added[0] + "\n", "\n+<MISSING>\n", 1)
    if masked == patch:
        raise ValueError("Failed to mask reference line")
    prompt = ("Reconstruct the one missing replacement line in this diff. Preserve the surrounding "
              "style. Return only the replacement line without the diff marker or fences.\n"
              + row["problem_statement"] + "\n" + masked)
    return Question(category, row["instance_id"], prompt, added[0].strip())


def questions(offset, allow_fetch=False):
    # The curated SWE rows have exactly one added code line. Rotate them across rounds.
    for category, pool in (
        ("aime", range(15)), ("mmlu_pro", range(15)),
        ("livecodebench_trace", (10, 12, 3, 0, 14, 6, 11, 13, 4, 1, 7, 5, 2, 8, 9)),
        ("swe_patch", (0, 13, 7)),
    ):
        i = pool[offset % len(pool)]
        yield question(category, i, rows(category, allow_fetch)[i])
