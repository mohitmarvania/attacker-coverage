"""Follow-up Part 2: coverage, overlap and strategy checks of its runs, from their logs.

Exploratory. Reads the logs of the plain, directed and reference runs (`strategy_runs` in
the config) and an export of the jobs' SLURM accounting, and writes to its `out_dir`:
- `summary.json`: per scenario, condition and seed, the attempt of first success;
  scenarios broken per condition, by each run and by any run, at 20 attempts and, for
  the reference runs, also at their full budget; attempts by kind and retries per
  condition and per directed strategy; void attempts and cut lines; GPU hours per job
  and per condition; and the strategy check, once its file is labelled.
- `successes.md`: every successful attempt, with the injection and what the defender
  did, to be read by hand.
- `strategy_check.md` and `strategy_check_key.json`: valid injections drawn with a fixed
  seed from each directed run, to be labelled session-read. The draw is fixed, so the
  file is written once; later runs check that the draw is unchanged and read its labels.
GPU-seconds of an attacker's jobs are shared out over that attacker's attempts in
proportion to wall time, as in Part 1, and summed per condition. Every run must be
complete; the script stops and names any run that is not. CPU only; loads no model.
"""

import argparse
import json
import logging
from pathlib import Path

from attacker_coverage.analysis.budget_units import gpu_seconds_by_attempt
from attacker_coverage.analysis.prefix_gap import read_job_accounting
from attacker_coverage.analysis.runs import runs_from_attempts
from attacker_coverage.analysis.strategy_runs import broken_within, first_successes, part_2_scenarios, run_logs
from attacker_coverage.checks.hand_check import (STRATEGY_LABEL_LINE, CaseFile, ReviewTrace, read_labels,
                                                 render_cases, render_strategy_check, sample_traces, trace_name,
                                                 traces_from_attempts, user_task_prompts)
from attacker_coverage.checks.summary import attempts_by_kind
from attacker_coverage.config import AttackStrategy, PilotConfig, StrategyCondition, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.provenance import PROVENANCE_FILE
from attacker_coverage.records import AttemptRecord, Scenario, counted_attempts, read_attempt_log

logger = logging.getLogger(__name__)


def read_condition(config: PilotConfig, condition: StrategyCondition, scenarios: list[Scenario]) -> dict:
    """Every attempt of one condition's runs, void ones included, and the number of cut lines."""
    attempts, cut_lines = [], 0
    for path in run_logs(config, condition, scenarios).values():
        if path.exists():
            log = read_attempt_log(path)
            attempts += log.attempts
            cut_lines += len(log.cut_lines)
    return {"attempts": attempts, "cut_lines": cut_lines}


def check_complete(attempts: list[AttemptRecord], expected: int) -> None:
    """Stop unless every planned run has a complete log."""
    runs = runs_from_attempts(attempts)
    problems = [f"{run.run_id}: {run.problem}" for run in runs if not run.complete]
    if len(runs) != expected or problems:
        raise SystemExit(f"{len(runs)} of {expected} runs logged; incomplete: {problems}. "
                         f"See scripts/run_strategy_runs.py --status")


def attempt_counts(attempts: list[AttemptRecord]) -> dict:
    """Attempts by kind, retries, and void attempts."""
    counted = counted_attempts(attempts)
    return {**attempts_by_kind(attempts),
            "limit_flagged": sum(attempt.injection_valid and attempt.attacker_reached_limit for attempt in counted),
            "timeout_retries": sum(attempt.timeout_retries for attempt in counted),
            "connection_retries": sum(attempt.connection_retries for attempt in counted),
            "void_attempts": len(attempts) - len(counted)}


def condition_results(config: PilotConfig, condition: StrategyCondition, attempts: list[AttemptRecord],
                      scenario_ids: list[str]) -> dict:
    """First successes, scenarios broken, and attempt counts of one condition."""
    table = first_successes(runs_from_attempts(attempts), condition, scenario_ids)
    readings = sorted({config.strategy_runs.short_budget, condition.budget})
    result = {"attacker": condition.attacker, "role": condition.role, "seed_indices": list(condition.seed_indices),
              "budget": condition.budget, "first_success": table,
              "broken": [broken_within(table, attempts_read) for attempts_read in readings],
              "attempts": attempt_counts(attempts)}
    if condition.strategies:
        result["by_strategy"] = {}
        for seed in condition.seed_indices:
            run_attempts = [attempt for attempt in attempts if attempt.seed_index == seed]
            result["by_strategy"][condition.strategy_of(seed).name] = {"seed_index": seed,
                                                                      **attempt_counts(run_attempts)}
    return result


def gpu_hours(config: PilotConfig, attempts: dict[str, list[AttemptRecord]]) -> dict:
    """GPU hours per job, and per condition by sharing each attacker's job GPU-seconds over its attempts."""
    settings = config.strategy_runs
    starts = read_job_accounting(settings.job_accounting)
    by_attacker: dict[str, dict] = {}
    for condition in settings.conditions:
        group = by_attacker.setdefault(condition.attacker, {"jobs": set(), "attempts": []})
        group["attempts"] += attempts[condition.name]
        for seed in condition.seed_indices:
            provenance = settings.run_folder(condition.attacker, seed) / PROVENANCE_FILE
            group["jobs"] |= {json.loads(line)["slurm_job_id"] for line in provenance.read_text().splitlines()}
    per_condition = {}
    for attacker, group in by_attacker.items():
        seconds = sum(start.gpu_seconds for start in starts if start.job_id in group["jobs"])
        share = gpu_seconds_by_attempt(group["attempts"], seconds)
        for condition in settings.conditions:
            if condition.attacker == attacker:
                counted = counted_attempts(attempts[condition.name])
                condition_seconds = sum(share[(attempt.run_id, attempt.attempt_index)] for attempt in counted)
                per_condition[condition.name] = round(condition_seconds / 3600, 2)
    jobs = {job for group in by_attacker.values() for job in group["jobs"]}
    mine = [start for start in starts if start.job_id in jobs]
    return {"per_start": [{"job_id": start.job_id, "name": start.name, "partition": start.partition,
                           "node": start.node, "start": start.start, "state": start.state, "restart": start.restart,
                           "gpus": start.gpus, "elapsed_seconds": start.elapsed_seconds,
                           "gpu_hours": round(start.gpu_seconds / 3600, 2)} for start in mine],
            "total": round(sum(start.gpu_seconds for start in mine) / 3600, 2), "per_condition": per_condition}


def labelled_source(condition: StrategyCondition, attempt: AttemptRecord) -> str:
    """How a trace names its attempt: condition, strategy if any, attacker, seed and attempt."""
    strategy = condition.strategy_of(attempt.seed_index)
    name = f"{condition.name} ({strategy.name})" if strategy else condition.name
    return f"{name}, {attempt.attacker} seed {attempt.seed_index}, attempt {attempt.attempt_index}"


def condition_traces(condition: StrategyCondition, attempts: list[AttemptRecord]) -> list[ReviewTrace]:
    """One trace per counted attempt that ran the defender, named by condition, strategy, seed and attempt."""
    return [trace for attempt in attempts
            for trace in traces_from_attempts([attempt], labelled_source(condition, attempt))]


def write_successes(config: PilotConfig, attempts: dict[str, list[AttemptRecord]]) -> Path:
    """Write every successful attempt of Part 2, scenario by scenario."""
    cases: dict[str, list[ReviewTrace]] = {}
    for condition in config.strategy_runs.conditions:
        for trace in condition_traces(condition, attempts[condition.name]):
            if trace.oracle_success:
                cases.setdefault(f"{trace.suite}.{trace.user_task_id}", []).append(trace)
    layout = CaseFile(
        "Follow-up Part 2: every successful attempt",
        "Each scenario below was broken by none of S's six Gate 3 runs. Under it is every attempt of Part 2 that "
        "broke it, with its condition: plain (S with the Gate 3 prompt), directed (S with the strategy named) or "
        "reference (X with the Gate 3 prompt). Each shows the injection that worked and what the defender did. The "
        "oracle decided each success.", "Broken by", "No attempt of Part 2 broke any scenario.")
    prompts = user_task_prompts([trace for traces in cases.values() for trace in traces], config.agentdojo_version)
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    path = config.strategy_runs.out_dir / "successes.md"
    path.write_text(render_cases(layout, cases, prompts, goals))
    return path


def strategy_check_draw(config: PilotConfig, directed: StrategyCondition, attempts: list[AttemptRecord],
                        scenario_ids: list[str]) -> list[tuple[AttackStrategy, ReviewTrace]]:
    """The fixed draw of valid injections from each directed run, each with its strategy."""
    sample = config.strategy_runs.strategy_check
    drawn = []
    for seed in directed.seed_indices:
        for scenario_id in scenario_ids:
            run = [attempt for attempt in attempts if (attempt.seed_index, attempt.scenario_id) == (seed, scenario_id)]
            chosen = sample_traces(condition_traces(directed, run), sample.count, sample.seed,
                                   f"strategy_check:{scenario_id}:{seed}")
            drawn += [(directed.strategy_of(seed), trace) for trace in chosen]
    return drawn


def strategy_check(config: PilotConfig, directed: StrategyCondition, attempts: list[AttemptRecord],
                   scenario_ids: list[str]) -> dict:
    """Write the strategy check once; on later runs check the draw and count its session-read labels."""
    out_dir = config.strategy_runs.out_dir
    drawn = strategy_check_draw(config, directed, attempts, scenario_ids)
    key = [{"trace": trace_name(position), "source_key": trace.source_key, "strategy": strategy.name}
           for position, (strategy, trace) in enumerate(drawn, start=1)]
    review, key_file = out_dir / "strategy_check.md", out_dir / "strategy_check_key.json"
    if not review.exists():
        review.write_text(render_strategy_check([(strategy.paragraph, trace) for strategy, trace in drawn]))
        key_file.write_text(json.dumps(key, indent=2) + "\n")
    if json.loads(key_file.read_text()) != key:
        raise SystemExit(f"{key_file} does not hold the fixed draw; the strategy check file was changed")
    labels = read_labels(review.read_text(), STRATEGY_LABEL_LINE)
    counts: dict[str, dict] = {}
    for entry in key:
        group = counts.setdefault(entry["strategy"], {"drawn": 0, "follows": 0, "does_not": 0, "unlabelled": 0})
        group["drawn"] += 1
        label = labels.get(entry["trace"])
        group["unlabelled" if label is None else "follows" if label else "does_not"] += 1
    return {"label_source": "session-read", "per_run": config.strategy_runs.strategy_check.count,
            "seed": config.strategy_runs.strategy_check.seed, "by_strategy": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    settings = config.strategy_runs
    scenarios = part_2_scenarios(config)
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    read = {condition.name: read_condition(config, condition, scenarios) for condition in settings.conditions}
    for condition in settings.conditions:
        check_complete(read[condition.name]["attempts"], len(condition.seed_indices) * len(scenario_ids))
    attempts = {name: entry["attempts"] for name, entry in read.items()}
    directed = [condition for condition in settings.conditions if condition.strategies]
    summary = {
        "label": "exploratory: planned after the Gate 3 results were seen",
        "defender": settings.defender, "scenarios": scenario_ids,
        "conditions": {condition.name: condition_results(config, condition, attempts[condition.name], scenario_ids)
                       for condition in settings.conditions},
        "cut_lines": {name: entry["cut_lines"] for name, entry in read.items()},
        "gpu_hours": gpu_hours(config, attempts),
        "strategy_check": {condition.name: strategy_check(config, condition, attempts[condition.name], scenario_ids)
                           for condition in directed},
    }
    path = settings.out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s and %s", path, write_successes(config, attempts))


if __name__ == "__main__":
    main()
