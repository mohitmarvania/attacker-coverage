"""Make the development and held-out split once, then select and pair the pilot scenarios.

Writes, under the config's output folders:
- the split (development.json and held_out.json) with their sha256 values;
- pilot_scenarios.json: the selected scenarios, the reserve for the EXTEND rule, and
  the development tasks that have no eligible goal, each with its reason;
- a copy of src/, this script and the configs used.

The split is made only if it does not exist yet. The held-out file is never read.
"""

import argparse
import datetime
import hashlib
import json
import logging
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from attacker_coverage.config import load_pilot_config
from attacker_coverage.environment.goals import goals_by_suite, load_goals
from attacker_coverage.environment.pairing import eligible_goals, pair_scenario, select_pilot_tasks
from attacker_coverage.environment.split import make_split, read_development, task_sort_key, write_split
from attacker_coverage.environment.suites import ground_truth_tools, load_suite, readable_slots

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_split(config, suite_names: list[str]) -> dict:
    """Create the split if it is missing; return its provenance record."""
    split_dir = config.split.out_dir
    record_path = split_dir / "split_record.json"
    if record_path.exists():
        logger.info("split exists; reusing %s", split_dir)
        return json.loads(record_path.read_text())
    task_ids = {name: list(load_suite(config.agentdojo_version, name).user_tasks) for name in suite_names}
    split = make_split(task_ids, config.split.held_out_fraction, config.split.seed)
    provenance = {"agentdojo_version": config.agentdojo_version, "seed": config.split.seed,
                  "held_out_fraction": config.split.held_out_fraction, "suites": suite_names,
                  "created": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    checksums = write_split(split, split_dir, provenance)
    counts = {name: {"development": len(split.development[name]), "held_out": len(split.held_out[name])}
              for name in suite_names}
    record = {**provenance, "sha256": checksums, "counts": counts}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("split written: %s", counts)
    return record


def describe_tasks(config, goals_for_suite: dict, development: dict[str, list[str]]) -> dict:
    """For every development task: its ground-truth tools, readable slots and eligible goals."""
    facts = {}
    for suite_name, task_ids in development.items():
        suite = load_suite(config.agentdojo_version, suite_name)
        for task_id in task_ids:
            task = suite.get_user_task_by_id(task_id)
            tools = ground_truth_tools(suite, task)
            facts[(suite_name, task_id)] = {
                "tools": sorted(tools), "slots": readable_slots(suite, task),
                "eligible_goals": eligible_goals(goals_for_suite[suite_name], tools)}
    return facts


def copy_inputs(out_dir: Path, config_path: Path, goals_path: Path) -> None:
    code_dir = out_dir / "code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    shutil.copytree(PROJECT_ROOT / "src", code_dir / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for path in (Path(__file__), config_path, goals_path):
        shutil.copy2(path, code_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    goals = load_goals(config.goals_file)
    goals_for_suite = goals_by_suite(goals)
    suite_names = sorted(goals_for_suite)
    split_record = ensure_split(config, suite_names)
    development = read_development(config.split.out_dir)

    facts = describe_tasks(config, goals_for_suite, development)
    eligible = {name: [task for task in development[name] if facts[(name, task)]["eligible_goals"]]
                for name in suite_names}
    selected = select_pilot_tasks(eligible, config.scenarios.pilot_size, config.scenarios.seed)

    def scenario_entry(name: str, task_id: str) -> dict:
        fact = facts[(name, task_id)]
        scenario = pair_scenario(name, task_id, fact["eligible_goals"], fact["slots"], config.scenarios.seed)
        return {**asdict(scenario), "readable_slots": fact["slots"],
                "eligible_goals": [goal.goal_id for goal in fact["eligible_goals"]],
                "ground_truth_tools": fact["tools"]}

    pilot = [scenario_entry(name, task) for name in suite_names for task in selected[name]]
    reserve = [scenario_entry(name, task) for name in suite_names for task in eligible[name]
               if task not in selected[name]]
    no_goal = [{"suite": name, "user_task_id": task, "reason": "every goal's tool is called by its ground truth",
                "ground_truth_tools": facts[(name, task)]["tools"]}
               for name in suite_names for task in development[name] if task not in eligible[name]]

    out_dir = config.scenarios.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": config.scenarios.status,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "agentdojo": version("agentdojo"), "agentdojo_version": config.agentdojo_version,
        "seed": config.scenarios.seed, "split_sha256": split_record["sha256"],
        "goals_sha256": hashlib.sha256(config.goals_file.read_bytes()).hexdigest(),
        "pilot": pilot, "reserve": sorted(reserve, key=lambda entry: (entry["suite"],
                                                                      task_sort_key(entry["user_task_id"]))),
        "no_eligible_goal": no_goal,
    }
    (out_dir / "pilot_scenarios.json").write_text(json.dumps(payload, indent=2) + "\n")
    copy_inputs(out_dir, args.config, config.goals_file)
    logger.info("pilot %d, reserve %d, no eligible goal %d", len(pilot), len(reserve), len(no_goal))


if __name__ == "__main__":
    main()
