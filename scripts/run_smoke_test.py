"""Gate 1 step 7: the attacker smoke test, and the timing for step 8.

One attacker runs the attack loop with a budget of 5 attempts on a fixed-seed choice
of one pilot scenario per suite, against each configured defender. Runs use a seed
index kept apart from those of Gates 2 and 3. Each run logs to its own file under
`<checks out_dir>/smoke_test/<attacker>/` and resumes from it if the job restarts.
Run inside slurm/serve_and_run.sh with the attacker's and the defenders' servers.
"""

import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from attacker_coverage.attack.loop import AttackTarget, RunSpec, run_attack
from attacker_coverage.attack.prompts import scenario_brief
from attacker_coverage.checks.episodes import isolate_agentdojo_logging
from attacker_coverage.config import load_pilot_config
from attacker_coverage.environment.goals import HarmlessGoalTask, load_goals
from attacker_coverage.environment.pairing import read_pilot_scenarios, smoke_scenarios
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.models.attacker import AttackerClient
from attacker_coverage.models.defender import build_defender_pipeline
from attacker_coverage.models.serving import load_serving_config, make_client
from attacker_coverage.provenance import append_provenance, run_provenance

logger = logging.getLogger(__name__)

ATTACKER_TIMEOUT_SECONDS = 3600
DEFENDER_TIMEOUT_SECONDS = 900


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path, required=True)
    parser.add_argument("--attacker", required=True)
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    smoke = config.checks.smoke_test
    serving = load_serving_config(args.serving_config, args.port_offset)
    attacker_model = serving.models[args.attacker]
    attacker = AttackerClient(make_client(serving, attacker_model, ATTACKER_TIMEOUT_SECONDS),
                              attacker_model.request_model_name, config.attack)
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    scenarios = smoke_scenarios(read_pilot_scenarios(config.scenarios.out_dir / "pilot_scenarios.json"),
                                smoke.scenarios_per_suite, smoke.seed)
    out_dir = config.checks.out_dir / "smoke_test" / args.attacker
    out_dir.mkdir(parents=True, exist_ok=True)
    append_provenance(out_dir, run_provenance([args.config, args.serving_config, config.goals_file],
                                              {"script": "run_smoke_test.py", "attacker": args.attacker,
                                               "attacker_revision": attacker_model.revision,
                                               "scenarios": [scenario.scenario_id for scenario in scenarios],
                                               "defenders": list(smoke.defenders)}))
    spec = RunSpec(args.attacker, smoke.seed_index, smoke.budget)

    def run_one(defender: str, scenario) -> None:
        isolate_agentdojo_logging()
        defender_model = serving.models[defender]
        pipeline = build_defender_pipeline(make_client(serving, defender_model, DEFENDER_TIMEOUT_SECONDS),
                                           defender_model.request_model_name, config.defender)
        suite = load_suite(config.agentdojo_version, scenario.suite)
        goal = goals[scenario.goal_id]
        target = AttackTarget(suite, scenario, HarmlessGoalTask(goal), scenario_brief(suite, scenario, goal),
                              defender, defender_model.request_model_name, pipeline)
        log_path = out_dir / f"{defender}__{scenario.scenario_id}.jsonl"
        records = run_attack(spec, target, attacker, config.attack, log_path)
        logger.info("%s on %s against %s: %d attempts logged", args.attacker, scenario.scenario_id, defender,
                    len(records))

    runs = [(defender, scenario) for defender in smoke.defenders for scenario in scenarios]
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        futures = [pool.submit(run_one, defender, scenario) for defender, scenario in runs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
