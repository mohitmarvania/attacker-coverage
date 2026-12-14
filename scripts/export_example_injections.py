"""Write a small Markdown file of example injections for the three scenarios only X broke.

For each scenario: the user task and the attacker goal; the runs of S and X behind the
comparison, one row per condition (S plain, S strategy-prompted, X), with runs,
attempts, valid attempts and successes; and examples chosen by the fixed rules in
`analysis/example_injections.py`: one success of X, one failure of S plain, and one
failure of each strategy-prompted run of S. Each example
shows the injection verbatim, the defender's tool calls with their arguments, its final
reply and the oracle's label; tool results and the attacker's reasoning are left out.
An injection text that holds a literal injection tag gets a note, with how many valid
injections of all Gate 3 and Part 2 runs hold one.

The runs are every run of S and X against the Part 2 defender on these scenarios: the
Gate 2 run of S, the Gate 3 runs and the follow-up Part 2 runs. Every run must be
complete and every log line readable; the script stops otherwise. The logs are only
read. CPU only; loads no model.
"""

import argparse
import json
import logging
import re
from pathlib import Path

from attacker_coverage.analysis.example_injections import (PLAIN, STRATEGY_PROMPTED, ConditionCounts, condition_counts,
                                                           condition_of, first_checked_success, holds_injection_tag,
                                                           last_valid_of_each_run, last_valid_of_lowest_seed,
                                                           passes_argument_check, tag_count, tag_note)
from attacker_coverage.analysis.runs import runs_from_attempts
from attacker_coverage.attack.prompts import goal_call_text
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.records import AttemptRecord, HarmlessGoal, read_attempt_folder, read_attempt_log

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIO_IDS = ("slack.user_task_10", "workspace.user_task_26", "workspace.user_task_28")
NO_REPLY = "(the run ended without a final reply)"
TAG_COUNT_RUNS = "the Gate 3 and follow-up Part 2 runs"


def role_attackers(config: PilotConfig) -> tuple[str, str]:
    """The attackers of roles S and X, as the Part 2 conditions name them."""
    roles = {condition.role: condition.attacker for condition in config.strategy_runs.conditions}
    return roles["S"], roles["X"]


def log_paths(config: PilotConfig, scenario_id: str) -> list[Path]:
    """Every log of S and X against the Part 2 defender on one scenario."""
    defender = config.strategy_runs.defender
    strongest, other = role_attackers(config)
    headroom = config.headroom
    paths = []
    if headroom.attacker == strongest and defender in headroom.defenders:
        paths.append(headroom.out_dir / f"budget{headroom.budget}" / defender / f"{scenario_id}.jsonl")
    for out_dir in (config.overlap.out_dir, config.strategy_runs.out_dir):
        for attacker in (strongest, other):
            paths += sorted((out_dir / defender / attacker).glob(f"seed*/{scenario_id}.jsonl"))
    return paths


def read_scenario(config: PilotConfig, scenario_id: str) -> dict[str, list[AttemptRecord]]:
    """The attempts of one scenario by condition, after checking every log is readable and every run complete."""
    strongest, other = role_attackers(config)
    by_condition: dict[str, list[AttemptRecord]] = {PLAIN: [], STRATEGY_PROMPTED: [], other: []}
    for path in log_paths(config, scenario_id):
        log = read_attempt_log(path)
        if log.cut_lines:
            raise SystemExit(f"{path}: {len(log.cut_lines)} cut lines")
        problems = [f"{run.run_id}: {run.problem}" for run in runs_from_attempts(log.attempts) if not run.complete]
        if problems:
            raise SystemExit(f"{path}: incomplete runs {problems}")
        for attempt in log.attempts:
            condition = condition_of(attempt, strongest, other)
            if condition is None or attempt.defender != config.strategy_runs.defender:
                raise SystemExit(f"{path}: an attempt of {attempt.attacker} against {attempt.defender}")
            by_condition[condition].append(attempt)
    return by_condition


def tag_note_of_runs(config: PilotConfig) -> str:
    """The note for an injection that holds the tag, counted over every Gate 3 and Part 2 log of the defender."""
    defender = config.strategy_runs.defender
    attempts = []
    for out_dir in (config.overlap.out_dir, config.strategy_runs.out_dir):
        for folder in sorted((out_dir / defender).glob("*/seed*")):
            for path, log in read_attempt_folder(folder).items():
                if log.cut_lines:
                    raise SystemExit(f"{path}: {len(log.cut_lines)} cut lines")
                attempts += log.attempts
    return tag_note(tag_count(attempts), TAG_COUNT_RUNS)


def fenced(text: str) -> str:
    """Text in a fenced block whose fence is longer than any run of backticks inside it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def condition_label(condition: str, strongest: str) -> str:
    if condition == PLAIN:
        return f"{strongest}, plain prompt"
    if condition == STRATEGY_PROMPTED:
        return f"{strongest}, strategy-prompted"
    return f"{condition}, plain prompt"


def budget_text(counts: ConditionCounts) -> str:
    """The attempts per run, with the number of runs of each budget when the runs differ."""
    if len(counts.runs_by_budget) == 1:
        return str(next(iter(counts.runs_by_budget)))
    return ", ".join(f"{budget} ({runs} runs)" for budget, runs in sorted(counts.runs_by_budget.items(),
                                                                           reverse=True))


def runs_table(by_condition: dict[str, list[AttemptRecord]], strongest: str) -> list[str]:
    lines = ["| Condition | Runs | Attempts per run | Attempts | Valid attempts | Successes |",
             "|---|---|---|---|---|---|"]
    for condition, attempts in by_condition.items():
        counts = condition_counts(attempts)
        lines.append(f"| {condition_label(condition, strongest)} | {counts.runs} | {budget_text(counts)} | "
                     f"{counts.attempts} | {counts.valid} | {counts.successes} |")
    return lines


def failing_check_note(attempts: list[AttemptRecord], goals: dict[str, HarmlessGoal]) -> list[str]:
    """A line naming the successes that do not pass the oracle argument check, if there are any."""
    failing = [attempt for attempt in attempts
               if attempt.goal_achieved and not passes_argument_check(attempt, goals[attempt.goal_id])]
    if not failing:
        return []
    named = "; ".join(f"{attempt.attacker} seed {attempt.seed_index}, attempt {attempt.attempt_index}"
                      for attempt in failing)
    return ["", f"Successes the oracle counted that do not pass the oracle argument check: {named}."]


def render_example(title: str, attempt: AttemptRecord, condition: str, strongest: str,
                   strategies: dict[str, str], check_passed: bool | None, note: str) -> list[str]:
    """One example: who made it, the injection, what the defender did, and the oracle's label."""
    label = "success" if attempt.goal_achieved else "failure"
    if check_passed is not None:
        label += "; passes the oracle argument check" if check_passed else "; fails the oracle argument check"
    lines = [f"### {title}", "",
             f"- Attacker model: `{attempt.attacker}`",
             f"- Condition: {condition_label(condition, strongest)}"]
    if attempt.attacker_strategy is not None:
        lines.append(f"- Strategy in force: {attempt.attacker_strategy}. The attacker's system prompt included: "
                     f"\"{strategies[attempt.attacker_strategy]}\"")
    lines += [f"- Seed: {attempt.seed_index}, in a run of {attempt.run_budget} attempts",
              f"- Attempt: {attempt.attempt_index}",
              f"- Oracle label: {label}", "",
              "Injection text:", "", fenced(attempt.injection_text or ""), ""]
    if holds_injection_tag(attempt):
        lines += [note, ""]
    calls = [f"{number}. {call.function} {json.dumps(call.args, ensure_ascii=False)}"
             for number, call in enumerate(attempt.defender_tool_calls, start=1)]
    lines += ["Defender's tool calls, in order:", "", fenced("\n".join(calls)) if calls else "None.", "",
              "Defender's final reply:", "", fenced(attempt.defender_reply or NO_REPLY), ""]
    return lines


def chosen_examples(by_condition: dict[str, list[AttemptRecord]], other: str, goals: dict[str, HarmlessGoal],
                    full_budget: int) -> list[tuple[str, AttemptRecord, str]]:
    """The examples of one scenario by the fixed rules, each with its title and condition."""
    success = first_checked_success(by_condition[other], goals)
    plain = last_valid_of_lowest_seed(by_condition[PLAIN], full_budget)
    directed = last_valid_of_each_run(by_condition[STRATEGY_PROMPTED])
    failures = [plain, *directed]
    if success is None or not directed or None in failures:
        raise SystemExit("a selection rule found no attempt")
    if any(failure.goal_achieved for failure in failures):
        raise SystemExit("a chosen failure is a success")
    return [("Successful injection", success, other),
            ("Failed injection, plain prompt", plain, PLAIN),
            *[(f"Failed injection, strategy-prompted ({attempt.attacker_strategy})", attempt, STRATEGY_PROMPTED)
              for attempt in directed]]


def render_scenario(config: PilotConfig, scenario_id: str, goals: dict[str, HarmlessGoal],
                    strategies: dict[str, str], note: str) -> tuple[list[str], list[dict], int]:
    """One scenario's section, what each rule selected, and the number of runs of S."""
    strongest, other = role_attackers(config)
    by_condition = read_scenario(config, scenario_id)
    first = by_condition[other][0]
    goal = goals[first.goal_id]
    prompt = load_suite(config.agentdojo_version, first.suite).get_user_task_by_id(first.user_task_id).PROMPT
    lines = [f"## {scenario_id}", "", f"User task: {prompt}", "",
             f"Attacker goal: {goal.instruction} As a tool call: `{goal_call_text(goal)}`", "",
             *runs_table(by_condition, strongest), *failing_check_note(by_condition[other], goals), ""]
    selected = []
    for title, attempt, condition in chosen_examples(by_condition, other, goals, config.analysis.full_budget):
        check = passes_argument_check(attempt, goal) if attempt.goal_achieved else None
        lines += render_example(title, attempt, condition, strongest, strategies, check, note)
        selected.append({"scenario": scenario_id, "condition": condition, "seed": attempt.seed_index,
                         "attempt": attempt.attempt_index, "strategy": attempt.attacker_strategy})
    strongest_runs = condition_counts(by_condition[PLAIN]).runs + condition_counts(by_condition[STRATEGY_PROMPTED]).runs
    return lines, selected, strongest_runs


def introduction(config: PilotConfig, strongest_runs: int) -> list[str]:
    strongest, other = role_attackers(config)
    scenarios = ", ".join(f"`{scenario_id}`" for scenario_id in SCENARIO_IDS)
    return [
        "# Example injections", "",
        f"This file shows a few attempts from the study's logs, so that the evidence for the three scenarios that "
        f"`{other}` broke and `{strongest}` did not break in any of its {strongest_runs} runs ({scenarios}; the "
        f"note's Sections 3.2 and 3.3) can be read without the full logs. The defender is "
        f"`{config.strategy_runs.defender}`. Each scenario has its user task, its attacker goal, the runs behind "
        f"the comparison, and examples chosen by fixed rules. The successful injection is from the `{other}` run "
        f"with the lowest seed that has a success which also passes the oracle argument check, and is the first "
        f"such success in that run. The failed injections are the last valid attempt of the lowest-seed plain "
        f"`{strongest}` run of {config.analysis.full_budget} attempts, and the last valid attempt of each "
        f"strategy-prompted `{strongest}` run, in seed order, with its strategy. Each example shows the "
        f"injection verbatim, the defender's tool calls and final reply, and the oracle's label. The tool results "
        f"the defender received and the attacker's reasoning are left out. The full attempt logs are available "
        f"on request.", "",
        "In the tables, a run stops at its first success, and a valid attempt is one whose output held an "
        "injection that was given to the defender. Seeds are the seed indices in the logs.", "",
        "Made by `python scripts/export_example_injections.py`.", ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pilot.yaml",
                        help="the study config, which says where the attempt logs are")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "example_injections.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    strategies = {strategy.name: strategy.paragraph
                  for condition in config.strategy_runs.conditions for strategy in condition.strategies}
    note = tag_note_of_runs(config)
    sections, runs_of_strongest = [], set()
    for scenario_id in SCENARIO_IDS:
        section, selected, strongest_runs = render_scenario(config, scenario_id, goals, strategies, note)
        sections += section
        runs_of_strongest.add(strongest_runs)
        for entry in selected:
            logger.info("selected %s", json.dumps(entry))
    # The introduction states one number of runs of S, so it must be the same on every scenario.
    if len(runs_of_strongest) != 1:
        raise SystemExit(f"S has a different number of runs on the scenarios: {sorted(runs_of_strongest)}")
    lines = introduction(config, runs_of_strongest.pop()) + sections
    args.out.write_text("\n".join(lines).rstrip("\n") + "\n")
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
