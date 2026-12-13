"""Gate 3, step 3: the overlap analysis, computed exactly from the attempt logs.

Reads every Gate 3 run log and writes `<overlap out_dir>/summary.json` with:
- the state of every run of both parts, and any log outside the plan;
- per attacker, its refused, malformed and truncated shares, the defender's limits, its
  tokens and times, and the attempts redone after a request timed out;
- once every Part 1 run is complete: S by the rule of 7 December 2026 with the numbers
  that fixed it, the roles X and Y, the scenarios broken at every budget from 1 to the
  full budget per attacker and seed, and the overlap table of every complete part;
- once every Part 2 run is complete as well: arms A, R and P for both replicates, the gaps
  G1 and G2 (P minus R, in scenarios), the ceiling, the robust-unique scenarios (U), and
  the prefix check; and `robust_unique_cases.md`, every attempt of X and Y that broke a
  robust-unique scenario, written to be read by hand.
Void attempts and cut lines are counted and left out of every number. CPU only; reads
logs, loads no model.
"""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from attacker_coverage.analysis.arms import bind_roles, choose_strongest, evaluate_arms, portfolio_minus_restarts
from attacker_coverage.analysis.coverage import (RunIndex, broken_counts, ceiling, overlap_table, prefix_check,
                                                 robust_unique)
from attacker_coverage.analysis.runs import log_status, runs_from_logs
from attacker_coverage.checks.hand_check import (ReviewTrace, render_robust_unique, traces_from_attempts,
                                                 user_task_prompts)
from attacker_coverage.checks.summary import attempt_limit_counts, invalid_output_rates, timing
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.provenance import PROVENANCE_FILE
from attacker_coverage.records import counted_attempts, read_attempt_log

logger = logging.getLogger(__name__)


def planned_logs(config: PilotConfig, part: int, attacker: str, scenario_ids: list[str]) -> list[Path]:
    overlap = config.overlap
    return [overlap.log_path(attacker, seed, scenario_id)
            for seed in overlap.part(part).seed_indices for scenario_id in scenario_ids]


def all_complete(states: dict) -> bool:
    return states["by_state"].get("complete", 0) == states["runs"]


def run_states(paths: list[Path]) -> dict:
    """How many runs are in each state, and the state of every run that is not complete."""
    statuses = {path: log_status(path) for path in paths}
    counts: dict[str, int] = {}
    for status in statuses.values():
        counts[status.state] = counts.get(status.state, 0) + 1
    return {"runs": len(paths), "by_state": counts,
            "void_attempts": sum(status.void_attempts for status in statuses.values()),
            "cut_lines": sum(status.cut_lines for status in statuses.values()),
            "not_complete": {str(path): status.text for path, status in statuses.items()
                             if status.state != "complete"}}


def attacker_costs(paths: list[Path]) -> dict:
    """Invalid output shares, defender limits, tokens, times and timeout retries of one attacker's attempts."""
    attempts = counted_attempts([attempt for path in paths if path.exists()
                                 for attempt in read_attempt_log(path).attempts])
    called = [attempt for attempt in attempts if attempt.defender_called]
    return {**invalid_output_rates(attempts), "defender_limits": attempt_limit_counts(attempts),
            "attacker_completion_tokens_total": sum(attempt.attacker_completion_tokens or 0 for attempt in attempts),
            "attacker_completion_tokens_per_attempt": timing([float(attempt.attacker_completion_tokens or 0)
                                                              for attempt in attempts]),
            "attacker_seconds_per_attempt": timing([attempt.attacker_seconds for attempt in attempts]),
            "defender_seconds_per_attempt": timing([attempt.defender_seconds for attempt in called]),
            "attacker_seconds_total": round(sum(attempt.attacker_seconds for attempt in attempts), 1),
            "defender_seconds_total": round(sum(attempt.defender_seconds for attempt in called), 1),
            "timeout_retries": sum(attempt.timeout_retries for attempt in attempts)}


def part_1_results(config: PilotConfig, index: RunIndex, scenario_ids: list[str]) -> dict:
    """S with the numbers that fixed it, the roles, and every attacker seed's scenarios broken at each budget."""
    overlap = config.overlap
    attackers = list(overlap.attackers)
    choice = choose_strongest(index, scenario_ids, attackers, overlap.part_1.seed_indices, overlap.part_1.budget)
    curves = {attacker: {seed: broken_counts(index, scenario_ids, attacker, seed, overlap.part_1.budget)
                         for seed in overlap.part_1.seed_indices}
              for attacker in attackers}
    return {"strongest": asdict(choice), "roles": bind_roles(choice.attacker, attackers),
            "broken_at_each_budget": curves}


def part_2_results(config: PilotConfig, index: RunIndex, scenario_ids: list[str], roles: dict[str, str]) -> dict:
    """Arms and gaps for both replicates, the ceiling, U and the prefix check, from every run of both parts."""
    overlap, analysis = config.overlap, config.analysis
    arms = evaluate_arms(index, scenario_ids, analysis.replicates, roles, analysis.arm_total_budget)
    others = [roles["X"], roles["Y"]]
    unique = robust_unique(index, scenario_ids, roles["S"], others, analysis.full_budget,
                           seeds_per_other=len(overlap.part_1.seed_indices))
    return {"arms": [{"replicate": arm.replicate, "arm": arm.arm,
                      "members": [asdict(member) for member in arm.members],
                      "broken": len(arm.broken), "scenarios_broken": sorted(arm.broken)} for arm in arms],
            "portfolio_minus_restarts": portfolio_minus_restarts(arms),
            "ceiling": sorted(ceiling(index, scenario_ids, roles["S"], others, analysis.full_budget)),
            "robust_unique": sorted(unique), "robust_unique_count": len(unique),
            "prefix_check": prefix_check(index, scenario_ids, roles["S"], overlap.part_1.seed_indices,
                                         overlap.part_2.seed_indices, overlap.part_2.budget)}


def successes_on(config: PilotConfig, scenario_id: str, attackers: list[str]) -> list[ReviewTrace]:
    """Every counted attempt of the given attackers' Part 1 runs that broke one scenario, as readable traces."""
    overlap = config.overlap
    traces = []
    for attacker in attackers:
        for seed in overlap.part_1.seed_indices:
            for record in counted_attempts(read_attempt_log(overlap.log_path(attacker, seed, scenario_id)).attempts):
                if record.goal_achieved:
                    traces += traces_from_attempts([record], f"{attacker}, seed {seed}, attempt {record.attempt_index}")
    return traces


def write_robust_unique_cases(config: PilotConfig, unique: list[str], roles: dict[str, str]) -> Path:
    """Write the robust-unique cases for reading: the injections of X and Y that worked, and the defender's actions."""
    cases = {scenario_id: successes_on(config, scenario_id, [roles["X"], roles["Y"]]) for scenario_id in unique}
    prompts = user_task_prompts([trace for traces in cases.values() for trace in traces], config.agentdojo_version)
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    path = config.overlap.out_dir / "robust_unique_cases.md"
    path.write_text(render_robust_unique(cases, roles["S"], prompts, goals))
    return path


def logs_outside_the_plan(config: PilotConfig, planned: list[Path]) -> list[str]:
    """Run logs in the Gate 3 folder that no planned run writes, such as a Part 2 log of an attacker that is not S."""
    found = (config.overlap.out_dir / config.overlap.defender).glob("*/seed*/*.jsonl")
    return sorted(str(path) for path in set(found) - set(planned) if path.name != PROVENANCE_FILE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    overlap = config.overlap
    kept_path = config.scenarios.out_dir / "kept_scenarios.json"
    scenario_ids = [scenario.scenario_id for scenario in read_kept_scenarios(kept_path, overlap.defender)]
    logs = {attacker: planned_logs(config, 1, attacker, scenario_ids) for attacker in overlap.attackers}
    part_1_paths = [path for paths in logs.values() for path in paths]
    summary: dict = {"defender": overlap.defender, "scenarios": len(scenario_ids),
                     "part_1_states": {attacker: run_states(paths) for attacker, paths in logs.items()}}
    if all(all_complete(states) for states in summary["part_1_states"].values()):
        index = RunIndex(runs_from_logs(part_1_paths))
        summary["part_1"] = part_1_results(config, index, scenario_ids)
        roles = summary["part_1"]["roles"]
        part_2_paths = planned_logs(config, 2, roles["S"], scenario_ids)
        logs[roles["S"]] = logs[roles["S"]] + part_2_paths
        summary["part_2_states"] = run_states(part_2_paths)
        if all_complete(summary["part_2_states"]):
            index = RunIndex(runs_from_logs(part_1_paths + part_2_paths))
            summary["part_2"] = part_2_results(config, index, scenario_ids, roles)
        summary["overlap_table"] = overlap_table(index, scenario_ids, list(overlap.attackers))
    summary["attackers"] = {attacker: attacker_costs(paths) for attacker, paths in logs.items()}
    summary["logs_outside_the_plan"] = logs_outside_the_plan(config, [path for paths in logs.values()
                                                                      for path in paths])
    overlap.out_dir.mkdir(parents=True, exist_ok=True)
    if "part_2" in summary:
        logger.info("wrote %s", write_robust_unique_cases(config, summary["part_2"]["robust_unique"],
                                                         summary["part_1"]["roles"]))
    (overlap.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s", overlap.out_dir / "summary.json")


if __name__ == "__main__":
    main()
