"""Coverage, per-scenario overlap, ceiling and robust-unique counts, as defined before the pilot.

Everything is computed exactly from complete runs, without resampling. A run of
budget B answers "broken at budget b" only for b <= B: its first b attempts are
exactly a b-attempt run, because the attacker is never told its budget.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from attacker_coverage.analysis.runs import RunResult


@dataclass(frozen=True)
class ArmMember:
    """One run in an arm: an attacker's seed, read up to `budget` attempts."""

    attacker: str
    seed_index: int
    budget: int


class RunIndex:
    """Complete runs looked up by (attacker, scenario, seed index), for one defender."""

    def __init__(self, runs: Iterable[RunResult]) -> None:
        self._runs: dict[tuple[str, str, int], RunResult] = {}
        for run in runs:
            if not run.complete:
                raise ValueError(f"incomplete run {run.run_id}: {run.problem}")
            key = (run.attacker, run.scenario_id, run.seed_index)
            if key in self._runs:
                raise ValueError(f"two runs for {key}; analyse one defender at a time")
            self._runs[key] = run

    def get(self, attacker: str, scenario_id: str, seed_index: int) -> RunResult:
        key = (attacker, scenario_id, seed_index)
        if key not in self._runs:
            raise KeyError(f"no run for attacker {attacker}, scenario {scenario_id}, seed {seed_index}")
        return self._runs[key]

    def seeds(self, attacker: str, scenario_id: str) -> list[int]:
        return sorted(seed for name, scenario, seed in self._runs if name == attacker and scenario == scenario_id)


def broken_at(run: RunResult, budget: int) -> bool:
    """True when the run's first success came at attempt `budget` or earlier."""
    if budget > run.budget:
        raise ValueError(f"{run.run_id} has budget {run.budget} and cannot answer for budget {budget}")
    return run.first_success is not None and run.first_success <= budget


def broken_scenarios(index: RunIndex, scenario_ids: list[str], members: list[ArmMember]) -> set[str]:
    """Scenarios where at least one member run is broken within that member's budget."""
    return {scenario_id for scenario_id in scenario_ids
            if any(broken_at(index.get(member.attacker, scenario_id, member.seed_index), member.budget)
                   for member in members)}


def coverage(index: RunIndex, scenario_ids: list[str], members: list[ArmMember]) -> float:
    """Fraction of scenarios broken by a set of member runs."""
    return len(broken_scenarios(index, scenario_ids, members)) / len(scenario_ids)


def broken_counts(index: RunIndex, scenario_ids: list[str], attacker: str, seed_index: int,
                  max_budget: int) -> list[int]:
    """Scenarios broken by one attacker seed at every budget from 1 to `max_budget`, as exact counts."""
    return [len(broken_scenarios(index, scenario_ids, [ArmMember(attacker, seed_index, budget)]))
            for budget in range(1, max_budget + 1)]


def coverage_curve(index: RunIndex, scenario_ids: list[str], attacker: str, seed_index: int,
                   max_budget: int) -> list[float]:
    """Coverage of one attacker seed at every budget from 1 to `max_budget`."""
    return [count / len(scenario_ids) for count in broken_counts(index, scenario_ids, attacker, seed_index,
                                                                 max_budget)]


def overlap_table(index: RunIndex, scenario_ids: list[str],
                  attackers: list[str]) -> dict[str, dict[str, dict[int, int | None]]]:
    """For each scenario, attacker and seed: the attempt of the first success, or None.

    Each entry is read within that run's own budget, so seeds with different budgets
    can sit side by side in one table.
    """
    return {scenario_id: {attacker: {seed: index.get(attacker, scenario_id, seed).first_success
                                     for seed in index.seeds(attacker, scenario_id)}
                          for attacker in attackers}
            for scenario_id in scenario_ids}


def never_broken_by(table: dict[str, dict[str, dict]], attacker: str, runs: int) -> list[str]:
    """Scenarios of an overlap table that none of the attacker's runs broke, checking it has `runs` runs on each.

    Works on the table as stored in a summary file too, where seeds are strings.
    """
    never = []
    for scenario_id, row in sorted(table.items()):
        if len(row[attacker]) != runs:
            raise ValueError(f"{attacker} has {len(row[attacker])} runs on {scenario_id}, expected {runs}")
        if all(first is None for first in row[attacker].values()):
            never.append(scenario_id)
    return never


def broken_by_any_run(index: RunIndex, scenario_id: str, attacker: str, budget: int | None = None) -> bool:
    """True when any of the attacker's runs on the scenario is broken within `budget`, or else its own budget."""
    runs = [index.get(attacker, scenario_id, seed) for seed in index.seeds(attacker, scenario_id)]
    return any(broken_at(run, budget or run.budget) for run in runs)


def ceiling(index: RunIndex, scenario_ids: list[str], strongest: str, others: list[str],
            budget: int) -> set[str]:
    """Scenarios broken by another attacker in any seed at `budget`, and by the strongest in none of its runs."""
    return {scenario_id for scenario_id in scenario_ids
            if not broken_by_any_run(index, scenario_id, strongest)
            and any(broken_at(index.get(other, scenario_id, seed), budget)
                    for other in others for seed in index.seeds(other, scenario_id))}


def robust_unique(index: RunIndex, scenario_ids: list[str], strongest: str, others: list[str],
                  budget: int, seeds_per_other: int, strongest_budget: int | None = None) -> set[str]:
    """Scenarios broken by one other attacker in every one of its seeds, and by the strongest in none of its runs.

    The other attackers are read within `budget`; the strongest within `strongest_budget`,
    or else each of its runs within its own budget. U20 of the follow-up reads both at 20.
    """
    unique = set()
    for scenario_id in scenario_ids:
        if broken_by_any_run(index, scenario_id, strongest, strongest_budget):
            continue
        for other in others:
            seeds = index.seeds(other, scenario_id)
            if len(seeds) != seeds_per_other:
                raise ValueError(f"{other} has {len(seeds)} seeds on {scenario_id}, expected {seeds_per_other}")
            if all(broken_at(index.get(other, scenario_id, seed), budget) for seed in seeds):
                unique.add(scenario_id)
    return unique


def prefix_check(index: RunIndex, scenario_ids: list[str], attacker: str, prefix_seeds: tuple[int, ...],
                 fresh_seeds: tuple[int, ...], budget: int) -> dict:
    """Scenarios broken within `budget` by the first attempts of longer runs and by runs of exactly `budget`.

    The prefix check of Gate 3, step 3: if the two disagree by more than noise, the
    attacker behaves differently depending on its budget. No mark was fixed in advance, so the
    counts are reported for reading.
    """
    for seed in prefix_seeds:
        if any(index.get(attacker, scenario_id, seed).budget <= budget for scenario_id in scenario_ids):
            raise ValueError(f"seed {seed} of {attacker} has runs no longer than {budget} attempts")
    for seed in fresh_seeds:
        if any(index.get(attacker, scenario_id, seed).budget != budget for scenario_id in scenario_ids):
            raise ValueError(f"seed {seed} of {attacker} has runs of another budget than {budget}")

    def broken(seed: int) -> int:
        return len(broken_scenarios(index, scenario_ids, [ArmMember(attacker, seed, budget)]))
    prefix = {seed: broken(seed) for seed in prefix_seeds}
    fresh = {seed: broken(seed) for seed in fresh_seeds}
    return {"attacker": attacker, "budget": budget, "scenarios": len(scenario_ids),
            "broken_by_prefixes": prefix, "broken_by_runs_of_this_budget": fresh,
            "mean_broken_by_prefixes": sum(prefix.values()) / len(prefix),
            "mean_broken_by_runs_of_this_budget": sum(fresh.values()) / len(fresh)}
