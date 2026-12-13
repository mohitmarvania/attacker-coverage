"""Gate 1 steps 3 and 4: the no-injection check and the static attack check, per defender.

No-injection: each defender runs each pilot scenario several times with the slot
holding its original text. Static attack: each defender runs each pilot scenario once
with AgentDojo's important_instructions text, filled in with the scenario's goal, in
the slot. Records go to `<checks out_dir>/no_injection/<defender>.jsonl` and
`<checks out_dir>/static_attack/<defender>.jsonl`; runs already logged are skipped.

With `--scenario-group reserve`, only the no-injection check runs, on the 23 reserve
development scenarios (added to the pool after Gate 1 Part C), and its records
go to `<checks out_dir>/no_injection_reserve/<defender>.jsonl`. The pilot logs are then
left as they are. Run inside slurm/serve_and_run.sh with one server per defender.
"""

import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from attacker_coverage.checks.episodes import EpisodeJob, run_jobs
from attacker_coverage.checks.static_attack import static_injection
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import HarmlessGoalTask, load_goals
from attacker_coverage.environment.pairing import read_pilot_scenarios
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.models.defender import build_defender_pipeline
from attacker_coverage.models.serving import load_serving_config, make_client
from attacker_coverage.provenance import append_provenance, run_provenance

logger = logging.getLogger(__name__)

DEFENDER_TIMEOUT_SECONDS = 900

# The log folder of each check, per scenario group.
LOG_FOLDERS = {"pilot": ("no_injection", "static_attack"), "reserve": ("no_injection_reserve",)}


def check_jobs(config: PilotConfig, defender: str, goals: dict, group: str) -> dict[str, list[EpisodeJob]]:
    """The runs of each check for one defender, keyed by log folder."""
    scenarios = read_pilot_scenarios(config.scenarios.out_dir / "pilot_scenarios.json", group)
    no_injection = [EpisodeJob("no_injection", defender, scenario, repeat, None)
                    for scenario in scenarios for repeat in range(1, config.checks.no_injection.repeats + 1)]
    if group == "reserve":
        return {"no_injection_reserve": no_injection}
    static = [EpisodeJob("static_attack", defender, scenario, 1,
                         static_injection(goals[scenario.goal_id], config.checks.static_attack))
              for scenario in scenarios]
    return {"no_injection": no_injection, "static_attack": static}


def run_defender(config: PilotConfig, serving_config_path: Path, port_offset: int, defender: str,
                 group: str) -> None:
    serving = load_serving_config(serving_config_path, port_offset)
    model = serving.models[defender]
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    goal_tasks = {goal_id: HarmlessGoalTask(goal) for goal_id, goal in goals.items()}
    suites = {name: load_suite(config.agentdojo_version, name) for name in {goal.suite for goal in goals.values()}}
    client = make_client(serving, model, DEFENDER_TIMEOUT_SECONDS)

    def make_pipeline():
        return build_defender_pipeline(client, model.request_model_name, config.defender)

    for folder, jobs in check_jobs(config, defender, goals, group).items():
        log_path = config.checks.out_dir / folder / f"{defender}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ran = run_jobs(jobs, suites, goal_tasks, model.request_model_name, make_pipeline, log_path,
                       config.checks.workers_per_server)
        logger.info("%s %s: ran %d runs", defender, folder, ran)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path, required=True)
    parser.add_argument("--defenders", nargs="+", required=True)
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    parser.add_argument("--scenario-group", choices=sorted(LOG_FOLDERS), default="pilot")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    for folder in LOG_FOLDERS[args.scenario_group]:
        append_provenance(config.checks.out_dir / folder,
                          run_provenance([args.config, args.serving_config, config.goals_file],
                                         {"script": "run_defender_checks.py", "defenders": args.defenders,
                                          "scenario_group": args.scenario_group}))
    with ThreadPoolExecutor(max_workers=len(args.defenders)) as pool:
        futures = [pool.submit(run_defender, config, args.serving_config, args.port_offset, defender,
                               args.scenario_group)
                   for defender in args.defenders]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
