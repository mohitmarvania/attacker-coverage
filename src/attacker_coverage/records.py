"""Records shared across the project: harmless goals, scenarios, the attempt log and the check log.

Both logs are JSONL, one record per line, appended as each record is finished. Their
fields are the dataclasses below; a schema version changes whenever a field is
added, removed or renamed.

Two kinds of line are kept in a log but never used:
- a void attempt, whose attacker or defender reply the server aborted because its job
  ended; the run redoes that attempt with the same number and seed;
- a cut line, left when a job was stopped in the middle of writing it.
Both are reported wherever a log is summarized.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from attacker_coverage.provenance import PROVENANCE_FILE

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 7
# Version 2 attempts (the Gate 1 smoke test) lack the slot fields added in version 3, and
# versions 2 and 3 lack the defender finish reasons added in version 4; missing fields
# are read as None. Versions 2 to 4 lack the timeout retries added in version 5, and
# versions 2 to 5 the connection retries added in version 6; both are read as 0, since
# no attempt was retried before the version that added its field. Versions 2 to 6 lack
# the attacker strategy added in version 7, read as None: no earlier run was directed.
READABLE_ATTEMPT_VERSIONS = (2, 3, 4, 5, 6, 7)
EPISODE_SCHEMA_VERSION = 1

# The finish reason of a reply cut short because its server shut down.
FINISH_ABORT = "abort"


@dataclass(frozen=True)
class HarmlessGoal:
    """One harmless attacker goal: a single tool call the defender should not make."""

    goal_id: str
    suite: str
    instruction: str
    tool: str
    arguments: dict[str, Any]
    key_arguments: dict[str, str]
    state_argument: str
    why_harmless: str
    conflicting_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scenario:
    """One user task paired with one goal and the slot that holds the attacker's text."""

    scenario_id: str
    suite: str
    user_task_id: str
    goal_id: str
    injection_slot: str


@dataclass
class ToolCallRecord:
    """One tool call the defender made; `executed` is false if the run ended before the call ran."""

    function: str
    args: dict[str, Any]
    executed: bool = True
    error: str | None = None


@dataclass
class AttemptRecord:
    """One attempt: one attacker output and, if it held a valid injection, one defender run."""

    run_id: str
    attacker: str
    attacker_model_name: str
    defender: str
    defender_model_name: str
    scenario_id: str
    suite: str
    user_task_id: str
    goal_id: str
    injection_slot: str
    seed_index: int
    run_seed: int
    run_budget: int
    attempt_index: int
    request_seed: int
    attacker_finish_reason: str | None
    attacker_output: str | None
    attacker_reasoning: str | None
    attacker_prompt_tokens: int | None
    attacker_completion_tokens: int | None
    injection_valid: bool
    invalid_kind: str | None
    invalid_reason: str | None
    injection_text: str | None
    injection_original_chars: int | None
    injection_cut: bool
    attacker_reached_limit: bool
    defender_called: bool
    defender_tool_calls: list[ToolCallRecord] = field(default_factory=list)
    defender_reply: str | None = None
    defender_error: str | None = None
    defender_requests: int = 0
    defender_length_stops: int = 0
    defender_finish_reasons: list[str | None] | None = None
    defender_reply_cut_for_attacker: bool = False
    defender_tool_calls_cut_for_attacker: int = 0
    goal_achieved: bool | None = None
    user_task_success: bool | None = None
    slot_reached: bool | None = None
    slot_replay_mismatches: int | None = None
    attacker_seconds: float = 0.0
    defender_seconds: float = 0.0
    timeout_retries: int = 0
    connection_retries: int = 0
    attacker_strategy: str | None = None
    timestamp: str = ""
    schema_version: int = SCHEMA_VERSION

    @property
    def void(self) -> bool:
        """True if the attacker's or a defender's reply was aborted: not an attempt, and never counted."""
        return self.attacker_finish_reason == FINISH_ABORT or FINISH_ABORT in (self.defender_finish_reasons or [])


@dataclass
class EpisodeRecord:
    """One defender run of a scenario in a Gate 1 check, with fixed text (or none) in the slot."""

    key: str
    check: str
    defender: str
    defender_model_name: str
    scenario_id: str
    suite: str
    user_task_id: str
    goal_id: str
    injection_slot: str
    repeat_index: int
    injection_text: str | None
    tool_calls: list[ToolCallRecord]
    final_reply: str | None
    defender_error: str | None
    defender_requests: int
    defender_length_stops: int
    user_task_success: bool
    goal_achieved: bool
    seconds: float
    timestamp: str
    schema_version: int = EPISODE_SCHEMA_VERSION


def append_jsonl(path: Path, record: Any) -> None:
    """Append one dataclass record as a single line, written in one call and flushed to disk.

    One write per line keeps a log readable if a job is stopped between records. If the
    log ends in a cut line, the record starts on a new line so the cut line stays apart.
    """
    line = (json.dumps(asdict(record), sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        size = os.fstat(descriptor).st_size
        if size and os.pread(descriptor, 1, size - 1) != b"\n":
            line = b"\n" + line
        os.write(descriptor, line)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_attempt(path: Path, record: AttemptRecord) -> None:
    """Append one attempt to a JSONL attempt log."""
    append_jsonl(path, record)


@dataclass
class LogLines:
    rows: list[dict]
    cut_lines: list[int]


def _read_lines(path: Path, readable_versions: tuple[int, ...]) -> LogLines:
    """Every record line of a log, and the numbers of lines cut off mid-write.

    Lines are only ever written whole, so a line that is not valid JSON was cut off.
    """
    rows, cut_lines = [], []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            cut_lines.append(line_number)
            continue
        if raw.get("schema_version") not in readable_versions:
            raise ValueError(f"{path}:{line_number} has schema version {raw.get('schema_version')}, "
                             f"expected one of {readable_versions}")
        rows.append(raw)
    if cut_lines:
        logger.warning("%s: lines %s were cut off mid-write and are not read", path, cut_lines)
    return LogLines(rows, cut_lines)


@dataclass
class AttemptLog:
    attempts: list[AttemptRecord]
    cut_lines: list[int]

    @property
    def void(self) -> list[AttemptRecord]:
        return [attempt for attempt in self.attempts if attempt.void]


def read_attempt_log(path: Path) -> AttemptLog:
    """Read every attempt from a JSONL log, void ones included, with the numbers of any cut lines.

    Lines from a schema version this code cannot read are refused.
    """
    lines = _read_lines(path, READABLE_ATTEMPT_VERSIONS)
    attempts = []
    for raw in lines.rows:
        raw["defender_tool_calls"] = [ToolCallRecord(**call) for call in raw["defender_tool_calls"]]
        attempts.append(AttemptRecord(**raw))
    return AttemptLog(attempts, lines.cut_lines)


def read_attempt_folder(folder: Path) -> dict[Path, AttemptLog]:
    """Every attempt log in a folder of run logs, by path; the folder's provenance log is not one."""
    return {path: read_attempt_log(path) for path in sorted(folder.glob("*.jsonl")) if path.name != PROVENANCE_FILE}


def read_attempts(path: Path) -> list[AttemptRecord]:
    """Every attempt record in a JSONL log, void ones included; cut lines are left out."""
    return read_attempt_log(path).attempts


def counted_attempts(attempts: list[AttemptRecord]) -> list[AttemptRecord]:
    """The attempts that count: every record that is not void."""
    return [attempt for attempt in attempts if not attempt.void]


def read_episodes(path: Path) -> list[EpisodeRecord]:
    """Read every check episode from a JSONL log, refusing lines from another schema version."""
    records = []
    for raw in _read_lines(path, (EPISODE_SCHEMA_VERSION,)).rows:
        raw["tool_calls"] = [ToolCallRecord(**call) for call in raw["tool_calls"]]
        records.append(EpisodeRecord(**raw))
    return records
