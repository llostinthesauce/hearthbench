"""Context-clamp metadata for speed measurement CSVs."""
from __future__ import annotations

import csv
import fcntl
import re
from pathlib import Path

_LEGACY_CLAMP = re.compile(r"(?:ok_)?(clamped_ctx_\d+_to_\d+)")
_STATUS_SEPARATOR = " | "


def context_clamp(requested: int, used: int) -> str:
    if 0 < used < requested:
        return f"clamped_ctx_{requested}_to_{used}"
    return ""


def append_measurement(path: Path, fields: list[str], row: dict) -> None:
    """Keep a pre-existing CSV header and preserve clamp details in its status."""
    with path.open("a+", newline="") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        header = next(csv.reader(handle), None)
        handle.seek(0, 2)
        writer = csv.DictWriter(handle, fieldnames=header or fields, extrasaction="ignore")
        if header is None:
            writer.writeheader()
        elif "ctx_clamp" not in header and (clamp := row.get("ctx_clamp")):
            status = row["status"]
            legacy_status = f"ok_{clamp}" if status == "ok" else f"{status}{_STATUS_SEPARATOR}{clamp}"
            row = {**row, "status": legacy_status}
        writer.writerow(row)


def read_outcome(status: str, clamp: str) -> tuple[str, str, bool]:
    """Read a new or historical status, and recognize only defined successes."""
    if legacy := _LEGACY_CLAMP.fullmatch(status):
        return status, clamp or legacy[1], True
    primary, separator, annotation = status.rpartition(_STATUS_SEPARATOR)
    if not clamp and separator and _LEGACY_CLAMP.fullmatch(annotation):
        status = primary
        clamp = annotation
    return status, clamp, status == "ok"
