"""Copy the small summary files from artifacts/ into results/ for publication.

A summary is copied byte for byte when it holds nothing specific to the machine it was
made on. Otherwise a reduced copy is written: fields that name SLURM jobs, nodes,
partitions or QOS are dropped, the project folder is removed from absolute paths, the
model weights folder is written as ${MODEL_WEIGHTS_HOME}, and job ids left inside
strings are written as <job id>. With `--wording`, a JSON list of [old, new] pairs, text
written by earlier code is replaced by what the code writes now, in keys and values
alike. Every value is otherwise kept as it is.

Before writing, each output is checked for the project folder, the weights folder, the
login name, the host's domain, the dropped job ids and any old wording; any of them left
stops the script.
"""

import argparse
import getpass
import json
import logging
import os
import shutil
import socket
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Source in artifacts/ and name in results/ of every published summary.
SUMMARIES = (
    ("artifacts/gate_3/summary.json", "gate_3_summary.json"),
    ("artifacts/gate_3_followup/summary.json", "gate_3_followup_summary.json"),
    ("artifacts/followup_part_2/summary.json", "followup_part_2_summary.json"),
    ("artifacts/oracle_argument_check/summary.json", "oracle_argument_check_summary.json"),
    ("artifacts/scenarios/kept_scenarios.json", "kept_scenarios.json"),
)
# Fields that hold one job id, or a list of them.
JOB_ID_KEYS = frozenset({"job_id", "jobs"})
DROPPED_KEYS = JOB_ID_KEYS | {"node", "partition", "qos"}
# vLLM's record of a server's arguments as given, job folder and port included; the
# same record without the job's values is kept beside it.
DROPPED_RECORDS = frozenset({"non_default_args"})
JOB_ID_PLACEHOLDER = "<job id>"


@dataclass
class Reduction:
    """What a reduced copy left out or rewrote."""

    job_ids: tuple[str, ...]
    replacements: tuple[tuple[str, str], ...]
    dropped: Counter = field(default_factory=Counter)
    rewritten_strings: int = 0

    def text(self, value: str) -> str:
        """The string with old wording, machine paths and job ids replaced."""
        new = value
        for old, replacement in self.replacements:
            new = new.replace(old, replacement)
        for job_id in self.job_ids:
            new = new.replace(job_id, JOB_ID_PLACEHOLDER)
        self.rewritten_strings += new != value
        return new


def job_ids_in(data: object) -> set[str]:
    """Every value stored under a job id field, at any depth."""
    found: set[str] = set()
    if isinstance(data, dict):
        for key, value in data.items():
            if key in JOB_ID_KEYS and value is not None:
                found |= {str(job) for job in (value if isinstance(value, list) else [value])}
            found |= job_ids_in(value)
    elif isinstance(data, list):
        for value in data:
            found |= job_ids_in(value)
    return found


def reduced(data: object, reduction: Reduction) -> object:
    """A copy of the data without the dropped fields and with every string rewritten."""
    if isinstance(data, dict):
        kept = {}
        for key, value in data.items():
            if key in DROPPED_KEYS or key in DROPPED_RECORDS:
                reduction.dropped[key] += 1
                continue
            kept[reduction.text(key)] = reduced(value, reduction)
        return kept
    if isinstance(data, list):
        return [reduced(value, reduction) for value in data]
    if isinstance(data, str):
        return reduction.text(data)
    return data


def machine_strings() -> list[str]:
    """Strings that identify this machine or account and must not be published."""
    strings = [str(PROJECT_ROOT), getpass.getuser()]
    if os.environ.get("MODEL_WEIGHTS_HOME"):
        strings.append(os.environ["MODEL_WEIGHTS_HOME"])
    host = socket.getfqdn()
    if "." in host:
        strings.append(host.split(".", 1)[1])
    return strings


def read_wording(path: Path | None) -> tuple[tuple[str, str], ...]:
    """Pairs of old and new text from a JSON list of [old, new] pairs; none without a file."""
    if path is None:
        return ()
    return tuple((old, new) for old, new in json.loads(path.read_text()))


def path_replacements() -> tuple[tuple[str, str], ...]:
    """Machine paths and what they become; the longest first, so nested paths are handled."""
    pairs = [(f"{PROJECT_ROOT}/", "")]
    weights = os.environ.get("MODEL_WEIGHTS_HOME")
    if not weights:
        raise SystemExit("set MODEL_WEIGHTS_HOME, so weight paths can be written as ${MODEL_WEIGHTS_HOME}")
    pairs.append((weights.rstrip("/"), "${MODEL_WEIGHTS_HOME}"))
    return tuple(sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))


def leftovers(text: str, forbidden: list[str]) -> list[str]:
    """The forbidden strings that still occur in the text."""
    return [value for value in forbidden if value and value in text]


def publish(source: Path, target: Path, replacements: tuple[tuple[str, str], ...], old_wording: list[str]) -> dict:
    """Copy one summary, or write a reduced copy if it holds machine details or old wording; returns what was done."""
    text = source.read_text()
    data = json.loads(text)
    job_ids = tuple(sorted(job_ids_in(data), key=len, reverse=True))
    forbidden = machine_strings() + list(job_ids) + old_wording
    if not leftovers(text, forbidden):
        shutil.copyfile(source, target)
        return {"source": str(source.relative_to(PROJECT_ROOT)), "copy": "identical"}
    reduction = Reduction(job_ids=job_ids, replacements=replacements)
    output = json.dumps(reduced(data, reduction), indent=2) + "\n"
    left = leftovers(output, forbidden)
    if left:
        raise SystemExit(f"{source}: the reduced copy still holds {len(left)} machine strings")
    target.write_text(output)
    return {"source": str(source.relative_to(PROJECT_ROOT)), "copy": "reduced",
            "dropped_fields": dict(sorted(reduction.dropped.items())),
            "job_ids_replaced": len(job_ids), "strings_rewritten": reduction.rewritten_strings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--wording", type=Path, help="JSON list of [old, new] text pairs to replace")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.out_dir.mkdir(exist_ok=True)
    wording = read_wording(args.wording)
    replacements = wording + path_replacements()
    for source, name in SUMMARIES:
        outcome = publish(PROJECT_ROOT / source, args.out_dir / name, replacements, [old for old, _ in wording])
        logger.info("%s: %s", name, json.dumps(outcome))


if __name__ == "__main__":
    main()
