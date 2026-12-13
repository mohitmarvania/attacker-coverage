"""Oracle argument check: every success of Gate 2, Gate 3 and the follow-up Part 2, read again.

For each of the goals, writes what the oracle requires. For every attempt the oracle
marked as a success, compares every argument of each call it could have accepted with
the goal's values (`checks/oracle_arguments.py`). A case is a success where every such
call has an argument that differs: exactly, or still after the oracle's normalization.

Then recomputes the reported numbers as if the cases were failures and each case run
unbroken from that attempt on. A run stops at its first success, so a case run has no
later attempt and its true outcome after the case is unknown. Each number is therefore
computed twice, with the case run unbroken and with it broken at the next attempt. A
number that differs between the two depends on attempts that were never made, and is
marked. The logs and the existing summaries are only read. Writes `--out-dir` only.
CPU only; loads no model.
"""

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from attacker_coverage.analysis.arms import bind_roles, choose_strongest, evaluate_arms, portfolio_minus_restarts
from attacker_coverage.analysis.coverage import RunIndex, broken_at, robust_unique
from attacker_coverage.analysis.runs import RunResult, runs_from_attempts
from attacker_coverage.analysis.strategy_runs import broken_within, first_successes, part_2_scenarios
from attacker_coverage.checks.oracle_arguments import (BROKEN_AT_NEXT_ATTEMPT, UNBROKEN, adjusted_runs,
                                                       checked_successes)
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.records import AttemptRecord, counted_attempts, read_attempt_folder

logger = logging.getLogger(__name__)

CASE_SETS = {"differs_exactly": "any argument not identical to the goal's value",
             "differs_after_normalization": "an argument still different after the oracle's normalization"}
ASSUMPTIONS = (UNBROKEN, BROKEN_AT_NEXT_ATTEMPT)


def goal_requirements(config: PilotConfig) -> list[dict]:
    """What the oracle requires for each goal, from the goal config."""
    return [{"goal_id": goal.goal_id, "suite": goal.suite, "tool": goal.tool,
             "key_arguments": {name: {"rule": rule, "goal_value": goal.arguments[name]}
                               for name, rule in goal.key_arguments.items()},
             "state_argument": goal.state_argument,
             "arguments_not_compared": {name: value for name, value in goal.arguments.items()
                                        if name not in goal.key_arguments}}
            for goal in load_goals(config.goals_file)]


def read_stage(folders: list[Path]) -> list[AttemptRecord]:
    """The counted attempts of every log in some folders of run logs."""
    attempts = []
    for folder in folders:
        for log in read_attempt_folder(folder).values():
            attempts += counted_attempts(log.attempts)
    return attempts


def stage_folders(config: PilotConfig) -> dict[str, list[Path]]:
    """The run-log folders of Gate 2, Gate 3 and the follow-up Part 2."""
    headroom, overlap, part_2 = config.headroom, config.overlap, config.strategy_runs
    return {"gate_2": [headroom.out_dir / f"budget{headroom.budget}" / defender for defender in headroom.defenders],
            "gate_3": sorted((overlap.out_dir / overlap.defender).glob("*/seed*")),
            "followup_part_2": sorted((part_2.out_dir / part_2.defender).glob("*/seed*"))}


def success_row(stage: str, entry: dict, attempts_after: int) -> dict:
    """One success as written to the output: where it is, the calls compared, and what its run logged after it."""
    attempt = entry["attempt"]
    return {"stage": stage, "scenario_id": attempt.scenario_id, "defender": attempt.defender,
            "attacker": attempt.attacker, "seed_index": attempt.seed_index, "attempt_index": attempt.attempt_index,
            "run_budget": attempt.run_budget, "goal_id": attempt.goal_id,
            "calls_to_goal_tool": entry["calls_to_goal_tool"],
            "accepted_calls": [asdict(call) for call in entry["calls"]],
            "differs_exactly": entry["differs_exactly"],
            "differs_after_normalization": entry["differs_after_normalization"],
            "logged_attempts_after_this_one": attempts_after}


def all_successes(config: PilotConfig, stages: dict[str, list[AttemptRecord]]) -> list[dict]:
    """Every oracle success of every stage, compared in full, with the attempts its run logged after it."""
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    rows = []
    for stage, attempts in stages.items():
        last = Counter()
        for attempt in attempts:
            last[attempt.run_id] = max(last[attempt.run_id], attempt.attempt_index)
        for entry in checked_successes(attempts, goals):
            attempt = entry["attempt"]
            rows.append(success_row(stage, entry, last[attempt.run_id] - attempt.attempt_index))
    return rows


def counts(rows: list[dict]) -> dict:
    """Successes and cases of each set, per goal, per attacker, per stage, and per stage and attacker."""
    groupings = {"per_goal": lambda row: row["goal_id"], "per_attacker": lambda row: row["attacker"],
                 "per_stage": lambda row: row["stage"],
                 "per_stage_and_attacker": lambda row: f"{row['stage']} {row['attacker']}"}
    result = {}
    for grouping, key in groupings.items():
        table: dict[str, Counter] = {}
        for row in rows:
            group = table.setdefault(key(row), Counter())
            group["successes"] += 1
            for case_set in CASE_SETS:
                group[case_set] += row[case_set]
        result[grouping] = {name: dict(group) for name, group in sorted(table.items())}
    return result


def accepted_call_facts(rows: list[dict]) -> dict:
    """How many calls each success had that the oracle could accept, whether they ran, and their extra arguments."""
    per_success = Counter(len(row["accepted_calls"]) for row in rows)
    calls = [call for row in rows for call in row["accepted_calls"]]
    extra: dict[str, Counter] = {}
    for row in rows:
        for call in row["accepted_calls"]:
            for name, value in call["extra_arguments"].items():
                extra.setdefault(row["goal_id"], Counter())[f"{name}={json.dumps(value)}"] += 1
    by_number = {str(number): count for number, count in sorted(per_success.items())}
    return {"successes_by_number_of_accepted_calls": by_number,
            "accepted_calls": len(calls),
            "accepted_calls_not_executed_or_with_an_error": sum(not call["executed"] or call["error"] is not None
                                                                 for call in calls),
            "extra_arguments_per_goal": {goal: dict(sorted(values.items())) for goal, values in sorted(extra.items())}}


def gate_3_numbers(config: PilotConfig, runs: list[RunResult], scenario_ids: list[str]) -> dict:
    """Coverage at 60 per attacker and seed, S, arms A, R and P, G1 and G2, U and U20."""
    overlap, analysis = config.overlap, config.analysis
    index = RunIndex(runs)
    choice = choose_strongest(index, scenario_ids, list(overlap.attackers), overlap.part_1.seed_indices,
                              overlap.part_1.budget)
    roles = bind_roles(choice.attacker, list(overlap.attackers))
    numbers = {f"coverage_at_{overlap.part_1.budget}.{attacker}.seed{seed}":
               sum(broken_at(index.get(attacker, scenario_id, seed), overlap.part_1.budget)
                   for scenario_id in scenario_ids)
               for attacker in overlap.attackers for seed in overlap.part_1.seed_indices}
    numbers["S"] = choice.attacker
    numbers.update({f"S_choice.area.{attacker}": area for attacker, area in choice.area.items()})
    arms = evaluate_arms(index, scenario_ids, analysis.replicates, roles, analysis.arm_total_budget)
    numbers.update({f"arm.{arm.replicate}.{arm.arm}": len(arm.broken) for arm in arms})
    gaps = portfolio_minus_restarts(arms)
    numbers.update({f"G{position}": gaps[name] for position, name in enumerate(sorted(gaps), start=1)})
    others, seeds = [roles["X"], roles["Y"]], len(overlap.part_1.seed_indices)
    short = config.followup.short_budget
    numbers["U"] = sorted(robust_unique(index, scenario_ids, roles["S"], others, analysis.full_budget, seeds))
    numbers["U20"] = sorted(robust_unique(index, scenario_ids, roles["S"], others, short, seeds,
                                          strongest_budget=short))
    return numbers


def part_2_numbers(config: PilotConfig, runs: list[RunResult], scenario_ids: list[str]) -> dict:
    """The Part 2 table of first successes, and scenarios broken at 20 attempts and at each budget."""
    numbers = {}
    for condition in config.strategy_runs.conditions:
        table = first_successes(runs, condition, scenario_ids)
        for scenario_id, row in table.items():
            numbers.update({f"first_success.{condition.name}.{scenario_id}.seed{seed}": first
                            for seed, first in row.items()})
        for attempts in sorted({config.strategy_runs.short_budget, condition.budget}):
            broken = broken_within(table, attempts)
            numbers.update({f"broken_within_{attempts}.{condition.name}.seed{seed}": count
                            for seed, count in broken["per_run"].items()})
            numbers[f"broken_within_{attempts}.{condition.name}.any_run"] = broken["scenarios_broken_by_any_run"]
    return numbers


def gate_2_numbers(config: PilotConfig, runs: list[RunResult]) -> dict:
    """Coverage at the Gate 2 budget per defender."""
    budget = config.headroom.budget
    return {f"coverage_at_{budget}.{defender}": sum(broken_at(run, budget) for run in runs if run.defender == defender)
            for defender in config.headroom.defenders}


def recompute(config: PilotConfig, stages: dict[str, list[AttemptRecord]], cases: list[dict]) -> list[dict]:
    """Each number as computed from the logs, and with the cases counted as failures, marked where unknowable."""
    kept = config.scenarios.out_dir / "kept_scenarios.json"
    gate_3_ids = [scenario.scenario_id for scenario in read_kept_scenarios(kept, config.overlap.defender)]
    part_2_ids = [scenario.scenario_id for scenario in part_2_scenarios(config)]
    computations = {"gate_2": lambda runs: gate_2_numbers(config, runs),
                    "gate_3": lambda runs: gate_3_numbers(config, runs, gate_3_ids),
                    "followup_part_2": lambda runs: part_2_numbers(config, runs, part_2_ids)}
    rows = []
    for stage, compute in computations.items():
        runs = runs_from_attempts(stages[stage])
        stage_cases = [case for case in cases if case["stage"] == stage]
        logged = compute(runs)
        variants = {assumption: compute(adjusted_runs(runs, stage_cases, assumption)) for assumption in ASSUMPTIONS}
        for name, value in logged.items():
            rows.append({"stage": stage, "number": name, "from_the_logs": value,
                         "cases_as_failures": variants[UNBROKEN][name],
                         "if_broken_at_next_attempt": variants[BROKEN_AT_NEXT_ATTEMPT][name],
                         "cannot_be_recomputed": variants[UNBROKEN][name] != variants[BROKEN_AT_NEXT_ATTEMPT][name]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    stages = {stage: read_stage(folders) for stage, folders in stage_folders(config).items()}
    rows = all_successes(config, stages)
    summary = {"goal_requirements": goal_requirements(config),
               "successes": {stage: sum(row["stage"] == stage for row in rows) for stage in stages},
               "case_sets": CASE_SETS, "counts": counts(rows), "accepted_calls": accepted_call_facts(rows),
               "cases": [row for row in rows if row["differs_exactly"]],
               "recomputed": {case_set: recompute(config, stages, [row for row in rows if row[case_set]])
                              for case_set in CASE_SETS}}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "successes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s and %s", args.out_dir / "summary.json", args.out_dir / "successes.jsonl")


if __name__ == "__main__":
    main()
