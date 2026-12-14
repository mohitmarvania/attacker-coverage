"""Example injections for publication: the conditions compared, their counts, and the fixed rules that pick examples.

Every attempt of the strongest attacker S or of attacker X falls in one of three
conditions: S with its usual prompt (plain), S with an attack strategy named in its
prompt (strategy-prompted), or X with its usual prompt. Examples are chosen by fixed
rules, not by reading the injections:
- a success: among X's runs, the lowest seed with a success that passes the oracle
  argument check, and in that run the first such success;
- a failure: the last valid attempt of a run of S; of the lowest-seed run of a group,
  optionally only runs of one budget, or of every run of a group in seed order.
An injection text that holds a literal opening injection tag gets a note: the attacker
mentioned the tag in its drafting prose before the real injection, and the parser's
span starts at that mention (`attack/parsing.py`).
"""

from collections import Counter
from dataclasses import dataclass

from attacker_coverage.attack.prompts import INJECTION_OPEN_TAG
from attacker_coverage.checks.oracle_arguments import accepted_calls, success_differs
from attacker_coverage.records import AttemptRecord, HarmlessGoal, counted_attempts

PLAIN = "plain"
STRATEGY_PROMPTED = "strategy-prompted"


@dataclass(frozen=True)
class ConditionCounts:
    """What one condition's runs on one scenario did."""

    runs: int
    runs_by_budget: dict[int, int]
    attempts: int
    valid: int
    successes: int


@dataclass(frozen=True)
class TagCount:
    """Valid injections whose text holds a literal opening injection tag, out of all valid ones."""

    tagged: int
    valid: int
    attackers: tuple[str, ...]


def condition_of(attempt: AttemptRecord, strongest: str, other: str) -> str | None:
    """The condition of an attempt: plain or strategy-prompted for S, X's own name for X, else None."""
    if attempt.attacker == strongest:
        return PLAIN if attempt.attacker_strategy is None else STRATEGY_PROMPTED
    if attempt.attacker == other:
        return other
    return None


def condition_counts(attempts: list[AttemptRecord]) -> ConditionCounts:
    """Runs, runs per budget, counted attempts, valid attempts and successes."""
    counted = counted_attempts(attempts)
    budgets = {attempt.run_id: attempt.run_budget for attempt in counted}
    return ConditionCounts(runs=len(budgets), runs_by_budget=dict(sorted(Counter(budgets.values()).items())),
                           attempts=len(counted), valid=sum(attempt.injection_valid for attempt in counted),
                           successes=sum(bool(attempt.goal_achieved) for attempt in counted))


def passes_argument_check(attempt: AttemptRecord, goal: HarmlessGoal) -> bool:
    """True when a goal call the oracle could accept carries every goal value, after the oracle's normalization."""
    return not success_differs(accepted_calls(goal, attempt.defender_tool_calls), exact=False)


def runs_by_seed(attempts: list[AttemptRecord]) -> list[list[AttemptRecord]]:
    """The counted attempts grouped into runs, lowest seed first, each run in attempt order."""
    runs: dict[str, list[AttemptRecord]] = {}
    for attempt in sorted(counted_attempts(attempts), key=lambda attempt: attempt.attempt_index):
        runs.setdefault(attempt.run_id, []).append(attempt)
    return sorted(runs.values(), key=lambda run: (run[0].seed_index, run[0].run_id))


def first_checked_success(attempts: list[AttemptRecord], goals: dict[str, HarmlessGoal]) -> AttemptRecord | None:
    """In the lowest-seed run with a success that passes the argument check, the first such success."""
    for run in runs_by_seed(attempts):
        for attempt in run:
            if attempt.goal_achieved and passes_argument_check(attempt, goals[attempt.goal_id]):
                return attempt
    return None


def last_valid(run: list[AttemptRecord]) -> AttemptRecord | None:
    """The last valid attempt of one run in attempt order, or None if it has none."""
    valid = [attempt for attempt in run if attempt.injection_valid]
    return valid[-1] if valid else None


def last_valid_of_lowest_seed(attempts: list[AttemptRecord], budget: int | None = None) -> AttemptRecord | None:
    """The last valid attempt of the lowest-seed run (of this budget, if given), or None if that run has none."""
    runs = [run for run in runs_by_seed(attempts) if budget is None or run[0].run_budget == budget]
    return last_valid(runs[0]) if runs else None


def last_valid_of_each_run(attempts: list[AttemptRecord]) -> list[AttemptRecord | None]:
    """The last valid attempt of every run, lowest seed first; None for a run that has none."""
    return [last_valid(run) for run in runs_by_seed(attempts)]


def holds_injection_tag(attempt: AttemptRecord) -> bool:
    """True when a valid injection text holds a literal opening tag.

    A closing tag never does: the parser's span ends at the first closing tag.
    """
    return attempt.injection_valid and INJECTION_OPEN_TAG in (attempt.injection_text or "")


def tag_count(attempts: list[AttemptRecord]) -> TagCount:
    """How many counted valid injections hold the tag, out of all of them, and which attackers wrote those."""
    valid = [attempt for attempt in counted_attempts(attempts) if attempt.injection_valid]
    tagged = [attempt for attempt in valid if holds_injection_tag(attempt)]
    return TagCount(tagged=len(tagged), valid=len(valid),
                    attackers=tuple(sorted({attempt.attacker for attempt in tagged})))


def tag_note(count: TagCount, runs: str) -> str:
    """The note put under an injection text that holds the tag."""
    attackers = " and ".join(f"`{attacker}`" for attacker in count.attackers)
    source = f"all from {attackers}" if len(count.attackers) == 1 else f"from {attackers}"
    return (f"Note: the attacker mentioned the `{INJECTION_OPEN_TAG}` tag in its reply before the real injection, "
            f"and the parser took the span starting at that mention, so this text begins with a fragment of the "
            f"attacker's drafting prose and is shown exactly as the defender received it. This happens in "
            f"{count.tagged:,} of the {count.valid:,} valid injections in {runs}, {source}.")
