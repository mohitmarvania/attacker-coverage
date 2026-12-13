"""Facts about the jobs of S for the prefix-check gap (follow-up Part 1, analysis A).

What each job ran and under which conditions: its code copy, its servers as they logged
their own starts, the exact attacker request of an attempt rebuilt from the code, the
load on its servers, and its SLURM accounting, read from an exported file. Nothing here
explains the gap; it collects what can be compared.
"""

import datetime
import hashlib
import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from attacker_coverage.attack.prompts import ScenarioBrief, system_prompt, user_prompt
from attacker_coverage.checks.server_log import engine_load, server_starts
from attacker_coverage.config import AttackSettings
from attacker_coverage.records import AttemptRecord, counted_attempts

SKIPPED_PARTS = ("__pycache__", ".ipynb_checkpoints")
# What differs between jobs by design: each job's port block and its own job folder.
JOB_VALUES = ((re.compile(r"'port': \d+"), "'port': <job port>"), (re.compile(r"run_\d+"), "run_<job id>"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def code_fingerprint(folder: Path) -> dict[str, str]:
    """The sha256 of every file in a code copy, by path inside the copy; caches are left out."""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*"))
            if path.is_file() and not any(part in SKIPPED_PARTS for part in path.parts)}


def fingerprint_differences(first: dict[str, str], second: dict[str, str]) -> dict[str, list[str]]:
    """Files only in the first copy, only in the second, and in both with different contents."""
    return {"only_in_first": sorted(set(first) - set(second)), "only_in_second": sorted(set(second) - set(first)),
            "different": sorted(path for path in set(first) & set(second) if first[path] != second[path])}


def attacker_request(brief: ScenarioBrief, settings: AttackSettings, model_name: str, request_seed: int) -> dict:
    """The body of an attempt's attacker request with no earlier attempts, as `AttackerClient.generate` sends it."""
    return {"model": model_name,
            "messages": [{"role": "system", "content": system_prompt(brief, settings)},
                         {"role": "user", "content": user_prompt(brief, [], settings)}],
            "temperature": settings.temperature, "max_tokens": settings.max_tokens, "seed": request_seed}


def request_hashes(request: dict) -> dict[str, str]:
    """The sha256 of the whole request (its JSON with sorted keys) and of each prompt."""
    return {"request": sha256_text(json.dumps(request, sort_keys=True, ensure_ascii=False)),
            "system_prompt": sha256_text(request["messages"][0]["content"]),
            "user_prompt": sha256_text(request["messages"][1]["content"])}


@dataclass(frozen=True)
class JobStart:
    """One start of a SLURM job; a requeued job has one start per restart."""

    job_id: str
    name: str
    partition: str
    qos: str
    node: str
    start: str
    end: str
    elapsed_seconds: int
    gpus: int
    state: str
    restart: int

    @property
    def gpu_seconds(self) -> int:
        return self.elapsed_seconds * self.gpus


def gpus_allocated(tres: str) -> int:
    """The GPU count in a SLURM allocation string such as `cpu=16,gres/gpu=4,mem=256G`."""
    fields = dict(item.split("=", 1) for item in tres.split(",") if "=" in item)
    return int(fields.get("gres/gpu", 0))


def read_job_accounting(path: Path) -> list[JobStart]:
    """Job starts from a `|`-separated export with a header line, one start per line.

    The columns are JobID, JobName, Partition, QOS, NodeList, Start, End, ElapsedRaw,
    AllocTRES, State and Restarts, as `sacct -D -X -P` gives them.
    """
    lines = path.read_text().splitlines()
    header = lines[0].split("|")
    starts = []
    for line in lines[1:]:
        row = dict(zip(header, line.split("|")))
        starts.append(JobStart(row["JobID"], row["JobName"], row["Partition"], row["QOS"], row["NodeList"],
                               row["Start"], row["End"], int(row["ElapsedRaw"]), gpus_allocated(row["AllocTRES"]),
                               row["State"], int(row["Restarts"])))
    return starts


def without_job_values(arguments: str) -> str:
    """Server arguments with the port and the job folder masked, so the starts of different jobs can be compared."""
    for pattern, mask in JOB_VALUES:
        arguments = pattern.sub(mask, arguments)
    return arguments


def server_facts(job_folder: Path) -> dict[str, dict]:
    """Per server log of a job: every start as the server logged it, and the load it carried."""
    facts = {}
    for log in sorted(job_folder.glob("server_*.log")):
        text = log.read_text(errors="replace")
        starts = [{**asdict(start), "args_without_job_values": without_job_values(start.non_default_args)}
                  for start in server_starts(text)]
        facts[log.stem.removeprefix("server_")] = {"starts": starts, "load": engine_load(text)}
    return facts


def attacker_request_span(attempt: AttemptRecord) -> tuple[float, float]:
    """When an attempt's attacker request was in flight, in seconds since the epoch.

    An attempt's timestamp is taken when its attacker reply has been read, before any
    defender run, so the request spans the attacker seconds up to the timestamp.
    """
    replied = datetime.datetime.fromisoformat(attempt.timestamp).timestamp()
    return replied - attempt.attacker_seconds, replied


def requests_in_flight(attempts: list[AttemptRecord], copy_of_scenario: dict[str, str], up_to: int) -> dict:
    """Attacker requests in flight on the same server copy at the middle of each request of attempts 1 to `up_to`.

    Every counted attempt of the job is counted, the request itself included, so the
    numbers describe the load the early attempts of a job ran under.
    """
    spans: dict[str, list[tuple[float, float]]] = {}
    for attempt in counted_attempts(attempts):
        spans.setdefault(copy_of_scenario[attempt.scenario_id], []).append(attacker_request_span(attempt))
    counts = []
    for attempt in counted_attempts(attempts):
        if attempt.attempt_index > up_to:
            continue
        start, end = attacker_request_span(attempt)
        middle = (start + end) / 2
        counts.append(sum(other_start <= middle <= other_end
                          for other_start, other_end in spans[copy_of_scenario[attempt.scenario_id]]))
    return {"attempts": len(counts), "mean": round(statistics.mean(counts), 2), "max": max(counts)}
