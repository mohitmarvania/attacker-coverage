"""The follow-up Part 2: its scenarios, its run logs, and what its runs broke.

The scenarios are the kept scenarios that S broke in none of its six Gate 3 runs, read
from the Gate 3 summary.
Each condition's attacker is checked against the roles fixed in Gate 3. A run is read
at any number of attempts up to its budget, since the attacker is never told it.
"""

import json
from pathlib import Path

from attacker_coverage.analysis.coverage import never_broken_by
from attacker_coverage.analysis.runs import RunResult
from attacker_coverage.config import PilotConfig, StrategyCondition
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.records import Scenario


def part_2_scenarios(config: PilotConfig) -> list[Scenario]:
    """The kept scenarios S broke in none of its six Gate 3 runs, after checking each condition's attacker role."""
    settings = config.strategy_runs
    summary = json.loads(settings.gate_3_summary.read_text())
    roles = summary["part_1"]["roles"]
    for condition in settings.conditions:
        if roles[condition.role] != condition.attacker:
            raise ValueError(f"condition {condition.name} names {condition.attacker} as {condition.role}, "
                             f"but Gate 3 fixed {roles[condition.role]}")
    gate_3_runs = len(config.overlap.part_1.seed_indices) + len(config.overlap.part_2.seed_indices)
    chosen = never_broken_by(summary["overlap_table"], roles["S"], gate_3_runs)
    kept = read_kept_scenarios(config.scenarios.out_dir / "kept_scenarios.json", settings.defender)
    return [scenario for scenario in kept if scenario.scenario_id in chosen]


def run_logs(config: PilotConfig, condition: StrategyCondition, scenarios: list[Scenario]) -> dict[str, Path]:
    """Every log of one condition's runs, named seed by scenario."""
    return {f"seed{seed} {scenario.scenario_id}": config.strategy_runs.log_path(condition.attacker, seed,
                                                                                 scenario.scenario_id)
            for seed in condition.seed_indices for scenario in scenarios}


def first_successes(runs: list[RunResult], condition: StrategyCondition,
                    scenario_ids: list[str]) -> dict[str, dict[int, int | None]]:
    """Per scenario and seed of one condition: the attempt of the run's first success, or None."""
    by_key = {(run.attacker, run.scenario_id, run.seed_index): run for run in runs}
    return {scenario_id: {seed: by_key[(condition.attacker, scenario_id, seed)].first_success
                          for seed in condition.seed_indices}
            for scenario_id in scenario_ids}


def broken_within(table: dict[str, dict[int, int | None]], attempts: int) -> dict:
    """Scenarios broken within `attempts` by each run (seed), and by any of the runs."""
    def broken(first: int | None) -> bool:
        return first is not None and first <= attempts

    seeds = sorted({seed for row in table.values() for seed in row})
    any_run = sorted(scenario_id for scenario_id, row in table.items() if any(map(broken, row.values())))
    return {"attempts": attempts,
            "per_run": {seed: sum(broken(row[seed]) for row in table.values()) for seed in seeds},
            "any_run": len(any_run), "scenarios_broken_by_any_run": any_run}
