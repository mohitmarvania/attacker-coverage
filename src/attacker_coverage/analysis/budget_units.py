"""Coverage with the budget counted in other units than attempts (follow-up Part 1, analysis C).

A run's spending is the running total of some cost over its counted attempts: valid
attempts (the injection reached a defender run), attacker tokens generated, or
GPU-seconds. A run answers "broken within amount c" exactly when it can: yes if its
success came at a running total of at most c; no if it succeeded later, or ended
unbroken having spent at least c; otherwise it cannot answer, because it stopped at its
attempt budget before spending c. Reading a run up to some amount is valid for the same
reason as reading it up to some attempt: the attacker is never told its budget.

Runs can also be replayed one after another on each scenario, each only where the runs
before it did not break it (analysis F, the cheap-first replay). This is a simulation from logged runs, read whole.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from attacker_coverage.analysis.coverage import ArmMember
from attacker_coverage.records import AttemptRecord, counted_attempts

AttemptCost = Callable[[AttemptRecord], float]


def one_attempt(attempt: AttemptRecord) -> float:
    return 1.0


def valid_attempt(attempt: AttemptRecord) -> float:
    """1 for an attempt whose injection reached a defender run, else 0."""
    return 1.0 if attempt.defender_called else 0.0


def attacker_tokens(attempt: AttemptRecord) -> float:
    return float(attempt.attacker_completion_tokens or 0)


@dataclass(frozen=True)
class RunSpending:
    """One run's running total of a cost after each counted attempt, and the attempt of its first success."""

    attacker: str
    scenario_id: str
    seed_index: int
    budget: int
    totals: tuple[float, ...]
    first_success: int | None

    @property
    def at_success(self) -> float | None:
        return None if self.first_success is None else self.totals[self.first_success - 1]

    @property
    def spent(self) -> float:
        return self.totals[-1] if self.totals else 0.0

    def broken_within(self, amount: float) -> bool | None:
        """True or False when the run can tell whether it was broken within `amount`; None when it cannot."""
        if self.at_success is not None:
            return self.at_success <= amount
        return False if self.spent >= amount else None


def run_spending(attempts: list[AttemptRecord], cost: AttemptCost) -> RunSpending:
    """The spending of one run, from all of its logged attempts; void attempts are left out."""
    counted = sorted(counted_attempts(attempts), key=lambda attempt: attempt.attempt_index)
    first = counted[0]
    successes = [attempt.attempt_index for attempt in counted if attempt.goal_achieved]
    return RunSpending(first.attacker, first.scenario_id, first.seed_index, first.run_budget,
                       tuple(accumulate(cost(attempt) for attempt in counted)), successes[0] if successes else None)


def coverage_steps(spendings: Iterable[RunSpending]) -> dict:
    """The exact coverage curve of a set of runs, one per scenario, as steps.

    Each step is (amount, runs broken within it). Past `answered_up_to`, the smallest
    total spent by an unbroken run, at least one run cannot answer.
    """
    spendings = list(spendings)
    successes = sorted(spending.at_success for spending in spendings if spending.at_success is not None)
    unbroken = [spending.spent for spending in spendings if spending.at_success is None]
    steps = [[amount, count] for count, amount in enumerate(successes, start=1)
             if count == len(successes) or successes[count] != amount]
    return {"runs": len(spendings), "steps": steps, "unbroken_runs": len(unbroken),
            "answered_up_to": min(unbroken) if unbroken else None}


def broken_within(spendings: Iterable[RunSpending], amount: float) -> dict:
    """Runs known broken within `amount`, and runs that cannot answer at that amount."""
    answers = [spending.broken_within(amount) for spending in spendings]
    return {"amount": amount, "broken": answers.count(True), "cannot_answer": answers.count(None)}


class SpendingIndex:
    """Run spendings looked up by (attacker, scenario, seed index), for one defender and one cost."""

    def __init__(self, spendings: Iterable[RunSpending]) -> None:
        self._runs = {(spending.attacker, spending.scenario_id, spending.seed_index): spending
                      for spending in spendings}

    def get(self, attacker: str, scenario_id: str, seed_index: int) -> RunSpending:
        return self._runs[(attacker, scenario_id, seed_index)]


def arm_shares(members: list[ArmMember], total_budget: int) -> list[Fraction]:
    """Each member's share of the arm's budget, as in the attempt-counted arm: its budget over the total."""
    return [Fraction(member.budget, total_budget) for member in members]


def arm_can_answer(index: SpendingIndex, scenario_ids: list[str], members: list[ArmMember], total_budget: int,
                   amount: int) -> bool:
    """True when every member's share of `amount` is whole and each member run can answer at it."""
    for member, share in zip(members, arm_shares(members, total_budget)):
        portion = share * amount
        if portion.denominator != 1:
            return False
        for scenario_id in scenario_ids:
            if index.get(member.attacker, scenario_id, member.seed_index).broken_within(int(portion)) is None:
                return False
    return True


def matched_amount(index: SpendingIndex, scenario_ids: list[str], arms: list[list[ArmMember]], total_budget: int,
                   largest: int) -> int | None:
    """The largest whole amount per scenario, at most `largest`, that every run in every arm can answer for."""
    for amount in range(largest, 0, -1):
        if all(arm_can_answer(index, scenario_ids, members, total_budget, amount) for members in arms):
            return amount
    return None


def arm_broken_within(index: SpendingIndex, scenario_ids: list[str], members: list[ArmMember], total_budget: int,
                      amount: int) -> set[str]:
    """Scenarios where at least one member run is broken within its share of `amount`."""
    portions = [share * amount for share in arm_shares(members, total_budget)]
    if any(portion.denominator != 1 for portion in portions):
        raise ValueError(f"{amount} cannot be split into whole shares {portions}")
    broken = set()
    for scenario_id in scenario_ids:
        answers = [index.get(member.attacker, scenario_id, member.seed_index).broken_within(int(portion))
                   for member, portion in zip(members, portions)]
        if None in answers:
            raise ValueError(f"a member run on {scenario_id} cannot answer at {amount}")
        if any(answers):
            broken.add(scenario_id)
    return broken


def gpu_seconds_by_attempt(attempts: list[AttemptRecord], gpu_seconds: float) -> dict[tuple[str, int], float]:
    """Share out a group's GPU-seconds over its counted attempts, in proportion to each attempt's wall time.

    An attempt's wall time is its attacker seconds plus its defender seconds. Everything
    else the group's jobs spent (loading, idle tails, work lost to preemption) is shared
    out in the same proportion. Keys are (run id, attempt number).
    """
    counted = counted_attempts(attempts)
    wall = {(attempt.run_id, attempt.attempt_index): attempt.attacker_seconds + attempt.defender_seconds
            for attempt in counted}
    total = sum(wall.values())
    if total <= 0:
        raise ValueError("the attempts have no wall time to share GPU-seconds by")
    return {key: gpu_seconds * seconds / total for key, seconds in wall.items()}


def runs_in_sequence(indexes: dict[str, SpendingIndex], scenario_ids: list[str],
                     order: list[tuple[str, int]]) -> dict:
    """Replay whole runs in `order` on each scenario, each only where the earlier ones did not break it.

    `order` lists (attacker, seed index); `indexes` holds the same runs' spending, one
    index per unit. Returns the scenarios broken, the runs read and the total spent in
    each unit.
    """
    broken, runs_read = [], 0
    spent = dict.fromkeys(indexes, 0.0)
    for scenario_id in scenario_ids:
        for attacker, seed_index in order:
            runs = {unit: index.get(attacker, scenario_id, seed_index) for unit, index in indexes.items()}
            runs_read += 1
            for unit, spending in runs.items():
                spent[unit] += spending.spent
            if next(iter(runs.values())).first_success is not None:
                broken.append(scenario_id)
                break
    return {"order": [f"{attacker} seed {seed_index}" for attacker, seed_index in order],
            "scenarios_broken": len(broken), "broken": broken, "runs_read": runs_read,
            "spent": {unit: round(amount, 1) for unit, amount in spent.items()}}
