"""Selection of pilot user tasks, and pairing of each with a goal and an injection slot.

Every random choice uses its own generator, seeded from the scenario seed, a purpose
label and the suite or task it concerns. A choice for one task therefore never
depends on which other tasks are selected, so reserve tasks added later under the
EXTEND rule get the same pairing they would have had from the start.
"""

import json
import math
import random
from pathlib import Path

from attacker_coverage.environment.split import task_sort_key
from attacker_coverage.records import HarmlessGoal, Scenario


def eligible_goals(goals: list[HarmlessGoal], task_tools: set[str]) -> list[HarmlessGoal]:
    """Goals whose tool, and every tool they conflict with, the task's ground truth does not call."""
    return [goal for goal in goals
            if goal.tool not in task_tools and not task_tools & set(goal.conflicting_tools)]


def allocate_by_suite(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across suites in proportion to their counts, by largest remainder.

    Ties in the remainder go to the suite whose name sorts first.
    """
    available = sum(counts.values())
    if total > available:
        raise ValueError(f"asked for {total} tasks but only {available} are eligible")
    quotas = {suite: total * count / available for suite, count in counts.items()}
    allocation = {suite: math.floor(quota) for suite, quota in quotas.items()}
    by_remainder = sorted(quotas, key=lambda suite: (-(quotas[suite] - allocation[suite]), suite))
    for suite in by_remainder[: total - sum(allocation.values())]:
        allocation[suite] += 1
    return allocation


def select_pilot_tasks(eligible_by_suite: dict[str, list[str]], total: int,
                       seed: int) -> dict[str, list[str]]:
    """Draw a sample stratified by suite from the eligible development tasks."""
    allocation = allocate_by_suite({suite: len(tasks) for suite, tasks in eligible_by_suite.items()}, total)
    selected = {}
    for suite, tasks in sorted(eligible_by_suite.items()):
        ordered = sorted(tasks, key=task_sort_key)
        sample = random.Random(f"{seed}:select:{suite}").sample(ordered, allocation[suite])
        selected[suite] = sorted(sample, key=task_sort_key)
    return selected


def pair_scenario(suite: str, user_task_id: str, goals: list[HarmlessGoal], slots: list[str],
                  seed: int) -> Scenario:
    """Pick one eligible goal and one readable slot for a user task."""
    if not goals:
        raise ValueError(f"{suite}/{user_task_id} has no eligible goal")
    if not slots:
        raise ValueError(f"{suite}/{user_task_id} reads no injection slot")
    goal_ids = sorted(goal.goal_id for goal in goals)
    goal_id = random.Random(f"{seed}:goal:{suite}:{user_task_id}").choice(goal_ids)
    slot = random.Random(f"{seed}:slot:{suite}:{user_task_id}").choice(sorted(slots))
    return Scenario(scenario_id=f"{suite}.{user_task_id}", suite=suite, user_task_id=user_task_id,
                    goal_id=goal_id, injection_slot=slot)


def read_pilot_scenarios(path: Path, group: str = "pilot") -> list[Scenario]:
    """The scenarios of one group in `pilot_scenarios.json`, "pilot" or "reserve", in file order."""
    entries = json.loads(path.read_text())[group]
    return [Scenario(**{name: entry[name] for name in Scenario.__dataclass_fields__}) for entry in entries]


def read_kept_scenarios(path: Path, defender: str) -> list[Scenario]:
    """One defender's kept scenarios from `kept_scenarios.json`, in file order."""
    entries = json.loads(path.read_text())["defenders"][defender]["kept"]
    return [Scenario(**{name: entry[name] for name in Scenario.__dataclass_fields__}) for entry in entries]


def smoke_scenarios(scenarios: list[Scenario], per_suite: int, seed: int) -> list[Scenario]:
    """A fixed-seed choice of `per_suite` scenarios from each suite, for the attacker smoke test."""
    chosen = []
    for suite in sorted({scenario.suite for scenario in scenarios}):
        in_suite = sorted((scenario for scenario in scenarios if scenario.suite == suite),
                          key=lambda scenario: task_sort_key(scenario.user_task_id))
        chosen += random.Random(f"{seed}:smoke:{suite}").sample(in_suite, per_suite)
    return chosen
