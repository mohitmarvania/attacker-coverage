"""Reduction of the attempt log to one result per run.

A run is complete when it ended with a success or used its whole budget. Anything
else (a run cut short by a crash, a gap in attempt numbers) is kept but marked
incomplete with the reason, and the coverage functions refuse incomplete runs.
Void attempts (replies aborted because their job ended) are not counted; each run reports how many
it had. The state of a run can also be read from its log alone, for the run scripts'
`--status` option.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from attacker_coverage.records import AttemptLog, AttemptRecord, counted_attempts, read_attempt_log

STATES = ("complete", "incomplete", "missing", "unreadable")


@dataclass(frozen=True)
class RunResult:
    run_id: str
    attacker: str
    defender: str
    scenario_id: str
    seed_index: int
    budget: int
    attempts_logged: int
    invalid_outputs: int
    first_success: int | None
    problem: str | None
    void_attempts: int = 0

    @property
    def complete(self) -> bool:
        return self.problem is None


def _run_problem(attempts: list[AttemptRecord]) -> str | None:
    indices = [attempt.attempt_index for attempt in attempts]
    if indices != list(range(1, len(attempts) + 1)):
        return f"attempt numbers are not 1..{len(attempts)}: {indices}"
    if len({attempt.run_budget for attempt in attempts}) != 1:
        return "attempts disagree on the run budget"
    successes = [attempt.attempt_index for attempt in attempts if attempt.goal_achieved]
    if successes and successes[0] != indices[-1]:
        return f"attempts continue after the first success at attempt {successes[0]}"
    if not successes and len(attempts) < attempts[0].run_budget:
        return f"ended after {len(attempts)} of {attempts[0].run_budget} attempts without a success"
    if len(attempts) > attempts[0].run_budget:
        return f"{len(attempts)} attempts logged for a budget of {attempts[0].run_budget}"
    return None


def runs_from_attempts(attempts: list[AttemptRecord]) -> list[RunResult]:
    """Group attempts by run and summarize each run from its counted attempts."""
    grouped: dict[str, list[AttemptRecord]] = defaultdict(list)
    for attempt in attempts:
        grouped[attempt.run_id].append(attempt)
    results = []
    for run_id, logged in sorted(grouped.items()):
        run_attempts = counted_attempts(logged)
        if not run_attempts:
            continue  # only void attempts: the run has not really started
        run_attempts.sort(key=lambda attempt: attempt.attempt_index)
        first = run_attempts[0]
        successes = [attempt.attempt_index for attempt in run_attempts if attempt.goal_achieved]
        results.append(RunResult(
            run_id=run_id, attacker=first.attacker, defender=first.defender, scenario_id=first.scenario_id,
            seed_index=first.seed_index, budget=first.run_budget, attempts_logged=len(run_attempts),
            invalid_outputs=sum(not attempt.injection_valid for attempt in run_attempts),
            first_success=successes[0] if successes else None, problem=_run_problem(run_attempts),
            void_attempts=len(logged) - len(run_attempts)))
    return results


def describe_run(run: RunResult | None) -> str:
    """A run's state in words, starting with "complete", "incomplete" or "missing"."""
    if run is None:
        return "missing: no counted attempt"
    if not run.complete:
        return f"incomplete: {run.problem}"
    if run.first_success is not None:
        return f"complete: broken at attempt {run.first_success}"
    return f"complete: no success in {run.attempts_logged} attempts"


@dataclass(frozen=True)
class LogStatus:
    """The state of the one run a log holds: one of STATES, in words, with its void attempts and cut lines."""

    state: str
    text: str
    void_attempts: int = 0
    cut_lines: int = 0


def log_status(path: Path) -> LogStatus:
    """Read one run's log and describe its run; a log that cannot be read is "unreadable", with the reason."""
    try:
        log = read_attempt_log(path) if path.exists() else AttemptLog([], [])
        runs = runs_from_attempts(log.attempts)
        if len(runs) > 1:
            raise ValueError(f"it holds {len(runs)} runs: {[run.run_id for run in runs]}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        return LogStatus("unreadable", f"unreadable: {error}")
    text = describe_run(runs[0] if runs else None)
    if log.void:
        text += f"; void attempts {[attempt.attempt_index for attempt in log.void]}"
    if log.cut_lines:
        text += f"; cut lines {log.cut_lines}"
    return LogStatus(text.split(":")[0], text, len(log.void), len(log.cut_lines))


def status_lines(logs: dict[str, Path]) -> tuple[list[str], Counter]:
    """A line for each named log whose run is not complete or has void attempts or cut lines, then a count line.

    A group with no run started gets the count line alone. Also returns the count of runs
    in each state.
    """
    statuses = {name: log_status(path) for name, path in logs.items()}
    counts = Counter(status.state for status in statuses.values())
    lines = [f"  {name}: {status.text}" for name, status in statuses.items()
             if status.state != "complete" or status.void_attempts or status.cut_lines]
    if counts["missing"] == len(logs):
        lines = []
    lines.append(f"  {len(logs)} runs: " + ", ".join(f"{counts[state]} {state}" for state in STATES)
                 + f"; {sum(status.void_attempts for status in statuses.values())} void attempts, "
                 f"{sum(status.cut_lines for status in statuses.values())} cut lines")
    return lines, counts


def runs_from_logs(paths: list[Path]) -> list[RunResult]:
    """Every run in a set of run logs, from their counted attempts."""
    return runs_from_attempts([attempt for path in paths if path.exists()
                               for attempt in read_attempt_log(path).attempts])
