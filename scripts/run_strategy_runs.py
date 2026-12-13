"""Follow-up Part 2: plain, directed and reference runs on the scenarios S never broke in Gate 3.

Exploratory, planned after the Gate 3 results were seen. The scenarios are the kept
scenarios S broke in none of its six Gate 3 runs, read from the Gate 3 summary, and the
attacker of each condition is checked against the roles in the same summary. The conditions (`strategy_runs` in the config):
plain runs of S and reference runs of X send the Gate 3 attacker prompts unchanged; each
directed run of S adds its own strategy paragraph to the system prompt.

`--conditions` names the conditions a command runs, all with the same attacker, and
`--scenarios` limits it to some of the scenarios, so the runs can be split over jobs.
Runs are given to the attacker's server copies in turn, in the order of scenario,
condition and seed. Each run logs to `<out_dir>/<defender>/<attacker>/seed<k>/<scenario>.jsonl`
and resumes from it, so the same command can be run again after any stop; every log is
read before the first request. Run inside slurm/serve_and_run.sh with the defender's
server and every attacker copy named in `--attacker-servers`. On SIGUSR1 no run starts
a new attempt, and the script exits with STOPPED_EARLY once the attempts in progress
are logged.

With `--status` the script only reads the logs and prints the state of every run of
every condition. It starts nothing, and exits with 1 if a log cannot be read.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from attacker_coverage.analysis.runs import status_lines
from attacker_coverage.analysis.strategy_runs import part_2_scenarios, run_logs
from attacker_coverage.attack.loop import STOPPED_EARLY, PlannedRun, RunSpec, defender_targets, run_batch
from attacker_coverage.config import PilotConfig, StrategyCondition, load_pilot_config
from attacker_coverage.models.attacker import attacker_clients
from attacker_coverage.models.serving import load_serving_config
from attacker_coverage.provenance import append_provenance, run_provenance
from attacker_coverage.records import Scenario

logger = logging.getLogger(__name__)


def print_status(config: PilotConfig) -> bool:
    """Print the state of every Part 2 run from the logs alone; return False if a log cannot be read."""
    settings = config.strategy_runs
    scenarios = part_2_scenarios(config)
    print(f"Follow-up Part 2 against {settings.defender}, {settings.out_dir / settings.defender}")
    print(f"Scenarios: {', '.join(scenario.scenario_id for scenario in scenarios)}")
    readable = True
    for condition in settings.conditions:
        print(f"{condition.name}: {condition.attacker}, seeds {list(condition.seed_indices)}, "
              f"budget {condition.budget}")
        lines, counts = status_lines(run_logs(config, condition, scenarios))
        print("\n".join(lines))
        readable = readable and not counts["unreadable"]
    return readable


def chosen_scenarios(all_scenarios: list[Scenario], names: list[str] | None) -> list[Scenario]:
    """The scenarios a command runs: all of Part 2's, or those named with --scenarios."""
    if names is None:
        return all_scenarios
    known = {scenario.scenario_id for scenario in all_scenarios}
    if not set(names) <= known:
        raise SystemExit(f"--scenarios {sorted(set(names) - known)} are not Part 2 scenarios: {sorted(known)}")
    return [scenario for scenario in all_scenarios if scenario.scenario_id in names]


def planned_runs(config: PilotConfig, conditions: list[StrategyCondition], scenarios: list[Scenario],
                 servers: list[str]) -> list[PlannedRun]:
    """Every run of the chosen conditions on the chosen scenarios, given to the server copies in turn."""
    runs = [(scenario, condition, seed) for scenario in scenarios for condition in conditions
            for seed in condition.seed_indices]
    return [PlannedRun(scenario, RunSpec(condition.attacker, seed, condition.budget, condition.strategy_of(seed)),
                       config.strategy_runs.log_path(condition.attacker, seed, scenario.scenario_id),
                       servers[position % len(servers)])
            for position, (scenario, condition, seed) in enumerate(runs)]


def record_provenance(config: PilotConfig, args: argparse.Namespace, conditions: list[StrategyCondition],
                      planned: list[PlannedRun], attacker_revision: str) -> None:
    """Append what this command runs to the provenance of every seed folder it writes to."""
    for condition in conditions:
        for seed in condition.seed_indices:
            strategy = condition.strategy_of(seed)
            mine = [run for run in planned if run.spec.seed_index == seed and run.spec.attacker == condition.attacker]
            append_provenance(config.strategy_runs.run_folder(condition.attacker, seed), run_provenance(
                [args.config, args.serving_config, config.goals_file, config.scenarios.out_dir / "kept_scenarios.json",
                 config.strategy_runs.gate_3_summary],
                {"script": "run_strategy_runs.py", "condition": condition.name, "role": condition.role,
                 "attacker": condition.attacker, "attacker_revision": attacker_revision,
                 "defender": config.strategy_runs.defender, "budget": condition.budget, "seed_index": seed,
                 "strategy": strategy.name if strategy else None,
                 "strategy_paragraph": strategy.paragraph if strategy else None,
                 "attacker_server_of_scenario": {run.scenario.scenario_id: run.attacker_server for run in mine}}))


def run_conditions(config: PilotConfig, args: argparse.Namespace, stop: threading.Event) -> list[PlannedRun]:
    """Run every chosen run at once; return the runs left unfinished by `stop`."""
    conditions = [config.strategy_runs.condition(name) for name in args.conditions]
    attackers = {condition.attacker for condition in conditions}
    if len(attackers) != 1:
        raise SystemExit(f"the conditions {args.conditions} have different attackers {sorted(attackers)}; "
                         "run them in separate commands")
    attacker = attackers.pop()
    scenarios = chosen_scenarios(part_2_scenarios(config), args.scenarios)
    serving = load_serving_config(args.serving_config, args.port_offset)
    clients = attacker_clients(serving, attacker, args.attacker_servers, config.attack)
    planned = planned_runs(config, conditions, scenarios, args.attacker_servers)
    record_provenance(config, args, conditions, planned, serving.models[attacker].revision)
    defender = config.strategy_runs.defender
    return run_batch(planned, defender, defender_targets(config, serving, defender), clients, config.attack, stop)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--conditions", nargs="+", help="conditions to run, all with the same attacker")
    parser.add_argument("--scenarios", nargs="+", help="run only these of the Part 2 scenarios (default: all)")
    parser.add_argument("--attacker-servers", nargs="+",
                        help="serving keys of the attacker's server copies, all serving the conditions' attacker")
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    parser.add_argument("--status", action="store_true", help="only report the state of every run from the logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    if args.status:
        sys.exit(0 if print_status(config) else 1)
    if not (args.serving_config and args.conditions and args.attacker_servers):
        parser.error("--serving-config, --conditions and --attacker-servers are needed to run")

    stop = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: stop.set())
    unfinished = run_conditions(config, args, stop)
    if unfinished:
        logger.warning("stopped before the time limit with %d runs unfinished; run the same command again "
                       "to finish them", len(unfinished))
        raise SystemExit(STOPPED_EARLY)


if __name__ == "__main__":
    main()
