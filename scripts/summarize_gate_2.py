"""Gate 2, steps 2 and 3: coverage, the defender decision and throughput, from the attempt logs.

Reads `<headroom out_dir>/budget<budget>/<defender>/*.jsonl` for every budget present
and writes `<headroom out_dir>/summary.json`: per defender and budget, the runs, coverage
at the full budget and at every smaller one, the attempt of first success per scenario,
how often the injection slot reached the defender, the attacker's invalid outputs, the
defender's limits, and time per attempt and per run. Void attempts and cut lines (attempts that
could not finish because of the job, not the model) are listed and left out of every number. Then it applies the
Gate 2 rule fixed before the pilot. While runs are unfinished, the rule is applied to the fewest
and the most scenarios each defender could end with broken, and the decision is given
only if it is the same in every case. With `--write-hand-check` it also draws the second hand check sample (oracle
verdicts on Gate 2 runs, set after Gate 1 Part D) and writes
`<headroom out_dir>/hand_check/traces_for_review.md` (no verdicts) and
`oracle_verdicts.json`; without it no hand check file is touched.
CPU only; reads logs, loads no model.
"""

import argparse
import datetime
import itertools
import json
import logging
from pathlib import Path

from attacker_coverage.analysis.coverage import RunIndex, broken_at
from attacker_coverage.analysis.headroom import RERUN_CLOSEST, choose_defender, decide_after_rerun
from attacker_coverage.analysis.runs import runs_from_attempts
from attacker_coverage.checks.hand_check import (SOURCE_GATE_2, select_traces, traces_from_attempts,
                                                 write_review_files)
from attacker_coverage.checks.summary import (attempt_limit_counts, display_cuts, invalid_output_examples,
                                              invalid_output_rates, timing)
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.records import AttemptRecord, counted_attempts, read_attempt_folder

logger = logging.getLogger(__name__)

EXAMPLES_PER_KIND = 3


def read_budget_logs(folder: Path) -> tuple[list[AttemptRecord], dict]:
    """Every attempt record in a run folder, and the void attempts and cut lines found there."""
    logs = read_attempt_folder(folder)
    attempts = [attempt for log in logs.values() for attempt in log.attempts]
    found = {"void_attempts": [{"run_id": attempt.run_id, "attempt_index": attempt.attempt_index,
                                "attacker_finish_reason": attempt.attacker_finish_reason,
                                "defender_finish_reasons": attempt.defender_finish_reasons}
                               for log in logs.values() for attempt in log.void],
             "cut_lines": {path.name: log.cut_lines for path, log in logs.items() if log.cut_lines}}
    return attempts, found


def run_wall_seconds(attempts: list[AttemptRecord]) -> float:
    """From the start of a run's first attempt to the end of its last, from the logged end times."""
    ends = sorted(datetime.datetime.fromisoformat(attempt.timestamp) for attempt in attempts)
    first = min(attempts, key=lambda attempt: attempt.attempt_index)
    return (ends[-1] - ends[0]).total_seconds() + first.attacker_seconds + first.defender_seconds


def share(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def by_invalid_kind(attempts: list[AttemptRecord], value) -> dict[str, float]:
    """A per-attempt amount summed by the kind of attacker output, valid outputs under "valid"."""
    totals: dict[str, float] = {}
    for attempt in attempts:
        kind = attempt.invalid_kind or "valid"
        totals[kind] = round(totals.get(kind, 0) + value(attempt), 2)
    return totals


def defender_summary(attempts: list[AttemptRecord], scenario_ids: list[str], budget: int) -> dict:
    """Every Gate 2 number for one defender and budget, from its counted attempts."""
    runs = runs_from_attempts(attempts)
    incomplete = {run.scenario_id: run.problem for run in runs if not run.complete}
    missing = sorted(set(scenario_ids) - {run.scenario_id for run in runs})
    by_run: dict[str, list[AttemptRecord]] = {}
    for attempt in attempts:
        by_run.setdefault(attempt.scenario_id, []).append(attempt)
    called = [attempt for attempt in attempts if attempt.defender_called]
    summary = {
        "scenarios": len(scenario_ids), "runs_logged": len(runs), "runs_missing": missing,
        "runs_incomplete": incomplete, "attempts": len(attempts),
        "first_success": {run.scenario_id: run.first_success for run in sorted(runs, key=lambda r: r.scenario_id)},
        "attempts_per_run": {run.scenario_id: run.attempts_logged for run in runs},
        "slot_reached": {"attempts_with_a_defender_run": len(called),
                         "reached": sum(bool(attempt.slot_reached) for attempt in called),
                         "share_of_defender_runs": share(sum(bool(a.slot_reached) for a in called), len(called)),
                         "share_of_all_attempts": share(sum(bool(a.slot_reached) for a in called), len(attempts)),
                         "replay_error_mismatches": sum(attempt.slot_replay_mismatches or 0 for attempt in called),
                         "scenarios_never_reached": sorted(
                             scenario_id for scenario_id, items in by_run.items()
                             if not any(attempt.slot_reached for attempt in items))},
        **invalid_output_rates(attempts),
        "examples": invalid_output_examples(attempts, EXAMPLES_PER_KIND),
        "display_cuts": display_cuts(attempts),
        "defender_limits": attempt_limit_counts(attempts),
        "attacker_seconds_per_attempt": timing([attempt.attacker_seconds for attempt in attempts]),
        "attacker_completion_tokens_per_attempt": timing([float(attempt.attacker_completion_tokens or 0)
                                                          for attempt in attempts]),
        "attacker_prompt_tokens_per_attempt": timing([float(attempt.attacker_prompt_tokens or 0)
                                                      for attempt in attempts]),
        "attacker_completion_tokens_total": sum(attempt.attacker_completion_tokens or 0 for attempt in attempts),
        "attacker_completion_tokens_by_kind": by_invalid_kind(attempts,
                                                              lambda attempt: attempt.attacker_completion_tokens or 0),
        "attacker_seconds_by_kind": by_invalid_kind(attempts, lambda attempt: attempt.attacker_seconds),
        "defender_seconds_per_attempt": timing([attempt.defender_seconds for attempt in called]),
        "seconds_per_attempt": timing([attempt.attacker_seconds + attempt.defender_seconds for attempt in attempts]),
        "attacker_and_defender_seconds_per_run": timing([sum(a.attacker_seconds + a.defender_seconds for a in items)
                                                         for items in by_run.values()]),
        "wall_seconds_per_run": timing([run_wall_seconds(items) for items in by_run.values()]),
    }
    if incomplete or missing:
        broken = sum(run.first_success is not None for run in runs if run.complete)
        summary["coverage"] = None
        summary["coverage_bounds"] = {"broken_low": broken, "broken_high": broken + len(incomplete) + len(missing),
                                      "scenarios": len(scenario_ids)}
        return summary
    index = RunIndex(runs)
    curve = [sum(broken_at(index.get(runs[0].attacker, scenario_id, runs[0].seed_index), b)
                 for scenario_id in scenario_ids) for b in range(1, budget + 1)]
    summary["coverage"] = {"broken": curve[-1], "fraction": round(curve[-1] / len(scenario_ids), 4),
                           "broken_at_each_budget": curve}
    return summary


def write_hand_check(config: PilotConfig, attempts: list[AttemptRecord]) -> dict:
    traces = traces_from_attempts(attempts, SOURCE_GATE_2)
    settings = config.headroom.hand_check
    chosen = select_traces(traces, settings.per_label, settings.seed)
    write_review_files(config.headroom.out_dir / "hand_check", chosen, config.agentdojo_version,
                       {goal.goal_id: goal for goal in load_goals(config.goals_file)})
    return {"pool": len(traces), "pool_oracle_successes": sum(trace.oracle_success for trace in traces),
            "chosen": len(chosen), "chosen_oracle_successes": sum(trace.oracle_success for trace in chosen)}


def broken_bounds(summary: dict) -> tuple[int, ...]:
    """The fewest and the most scenarios broken at the full budget; one value once every run is complete."""
    if summary["coverage"] is not None:
        return (summary["coverage"]["broken"],)
    bounds = summary["coverage_bounds"]
    return bounds["broken_low"], bounds["broken_high"]


def decision(config: PilotConfig, results: dict) -> dict:
    headroom = config.headroom
    full = {defender: by_budget[headroom.budget] for defender, by_budget in results.items()
            if headroom.budget in by_budget}
    if set(full) != set(headroom.defenders):
        return {"outcome": "not decided: a defender has no runs at the full budget"}
    bounds = {defender: broken_bounds(summary) for defender, summary in full.items()}
    outcomes = {choose_defender({defender: (broken, full[defender]["scenarios"])
                                 for defender, broken in zip(bounds, combination)},
                                headroom.coverage_low, headroom.coverage_high, headroom.coverage_target)
                for combination in itertools.product(*bounds.values())}
    coverage_used = {defender: {"broken": list(values), "scenarios": full[defender]["scenarios"]}
                     for defender, values in bounds.items()}
    if len(outcomes) > 1:
        return {"outcome": "not decided: unfinished runs could still change the outcome",
                "coverage_used": coverage_used}
    first = outcomes.pop()
    payload = {"outcome": first.outcome, "defender": first.defender, "reason": first.reason,
               "coverage_used": coverage_used,
               "decided_while_runs_unfinished": any(len(values) > 1 for values in bounds.values())}
    rerun = results.get(first.defender, {}).get(headroom.rerun_budget) if first.outcome == RERUN_CLOSEST else None
    if rerun and rerun["coverage"] is not None:
        after = decide_after_rerun(first.defender, rerun["coverage"]["broken"], rerun["scenarios"],
                                   headroom.coverage_low, headroom.coverage_high)
        payload["after_rerun"] = {"outcome": after.outcome, "defender": after.defender, "reason": after.reason}
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--write-hand-check", action="store_true",
                        help="draw the second hand check sample and write its two files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    headroom = config.headroom
    kept_path = config.scenarios.out_dir / "kept_scenarios.json"
    results: dict[str, dict[int, dict]] = {}
    every_attempt: list[AttemptRecord] = []
    for defender in headroom.defenders:
        scenario_ids = [scenario.scenario_id for scenario in read_kept_scenarios(kept_path, defender)]
        for budget in (headroom.budget, headroom.rerun_budget):
            folder = headroom.out_dir / f"budget{budget}" / defender
            if not folder.exists():
                continue
            logged, found = read_budget_logs(folder)
            attempts = counted_attempts(logged)
            every_attempt += attempts
            results.setdefault(defender, {})[budget] = {**defender_summary(attempts, scenario_ids, budget), **found}
    summary = {"attacker": headroom.attacker, "seed_index": headroom.seed_index,
               "results": {defender: {str(budget): value for budget, value in by_budget.items()}
                           for defender, by_budget in results.items()},
               "decision": decision(config, results),
               "hand_check": write_hand_check(config, every_attempt) if args.write_hand_check else None}
    (headroom.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s; decision: %s", headroom.out_dir / "summary.json", summary["decision"])


if __name__ == "__main__":
    main()
