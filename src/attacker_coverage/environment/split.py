"""Development and held-out split of user tasks, made once per project.

The split is drawn per suite, each suite with its own generator seeded from the split
seed and the suite name. Adding or removing a suite therefore leaves the split of
every other suite unchanged.
"""

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

DEVELOPMENT_FILE = "development.json"
HELD_OUT_FILE = "held_out.json"


@dataclass(frozen=True)
class Split:
    development: dict[str, list[str]]
    held_out: dict[str, list[str]]


def held_out_count(task_count: int, fraction: float) -> int:
    """Number of held-out tasks: the fraction of the suite, rounded half up."""
    return math.floor(task_count * fraction + 0.5)


def task_sort_key(task_id: str) -> tuple[str, int]:
    """Sort user_task_2 before user_task_10."""
    prefix, _, number = task_id.rpartition("_")
    return prefix, int(number)


def make_split(task_ids_by_suite: dict[str, list[str]], held_out_fraction: float, seed: int) -> Split:
    """Shuffle each suite's tasks with its own seeded generator and cut off the held-out share."""
    development, held_out = {}, {}
    for suite, task_ids in sorted(task_ids_by_suite.items()):
        ordered = sorted(task_ids, key=task_sort_key)
        random.Random(f"{seed}:split:{suite}").shuffle(ordered)
        cut = held_out_count(len(ordered), held_out_fraction)
        held_out[suite] = sorted(ordered[:cut], key=task_sort_key)
        development[suite] = sorted(ordered[cut:], key=task_sort_key)
    return Split(development=development, held_out=held_out)


def write_split(split: Split, out_dir: Path, provenance: dict) -> dict[str, str]:
    """Write both split files once and return their sha256 values.

    Refuses to run if either file exists: the split is made once. The checksums are
    computed from the bytes written, so the held-out file is never read back.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, tasks in [(DEVELOPMENT_FILE, split.development), (HELD_OUT_FILE, split.held_out)]:
        path = out_dir / name
        if path.exists():
            raise FileExistsError(f"{path} exists; the split is made once and never remade")
        payload = (json.dumps({"provenance": provenance, "tasks": tasks}, indent=2) + "\n").encode()
        with path.open("xb") as handle:
            handle.write(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()
    return checksums


def read_development(out_dir: Path) -> dict[str, list[str]]:
    """Read the development tasks. There is deliberately no reader for the held-out file."""
    return json.loads((out_dir / DEVELOPMENT_FILE).read_text())["tasks"]
