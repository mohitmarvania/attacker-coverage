"""Gate 1 Part D, step 4: apply the scenario rule to all development scenarios.

Reads the no-injection logs of the 40 pilot scenarios (`<checks out_dir>/no_injection/`)
and of the 23 reserve scenarios (`<checks out_dir>/no_injection_reserve/`). For every
run it replays the logged tool calls to find whether the defender received the slot's
tool output, as in Gate 1 Part C. A scenario is kept for a defender if the slot's tool
output reached it in at least `min_slot_reached` of the `repeats` no-injection runs.
Writes:
- `<checks out_dir>/scenario_rule/runs.jsonl`: one row per run;
- `<scenarios out_dir>/kept_scenarios.json`: per defender, the kept scenarios with the
  number of tool calls in their user task's ground-truth solution, and the excluded
  scenarios with their reasons.
CPU only; no model and no new defender run.
"""

import argparse
import datetime
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

from attacker_coverage.checks.scenario_rule import scenario_verdicts
from attacker_coverage.checks.slot_replay import replay_for_slot
from attacker_coverage.config import load_pilot_config
from attacker_coverage.environment.pairing import read_pilot_scenarios
from attacker_coverage.environment.suites import ground_truth_call_count, load_suite
from attacker_coverage.records import read_episodes

logger = logging.getLogger(__name__)

RULE = ("the slot's tool output reaches the defender in at least min_slot_reached of the repeats "
        "no-injection runs (set on 4 December 2026, after Gate 1 Part C)")
LOG_FOLDERS = {"pilot": "no_injection", "reserve": "no_injection_reserve"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--defenders", nargs="+", default=["llama-3.1-8b-instruct", "meta-secalign-8b"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    scenario_file = config.scenarios.out_dir / "pilot_scenarios.json"
    groups = {group: read_pilot_scenarios(scenario_file, group) for group in LOG_FOLDERS}
    scenarios = {scenario.scenario_id: scenario for group in groups.values() for scenario in group}
    group_of = {scenario.scenario_id: group for group, items in groups.items() for scenario in items}
    suites = {name: load_suite(config.agentdojo_version, name) for name in {s.suite for s in scenarios.values()}}
    call_counts = {scenario_id: ground_truth_call_count(suites[scenario.suite],
                                                        suites[scenario.suite].get_user_task_by_id(scenario.user_task_id))
                   for scenario_id, scenario in scenarios.items()}

    log_paths = [config.checks.out_dir / folder / f"{defender}.jsonl"
                 for folder in LOG_FOLDERS.values() for defender in args.defenders]
    records = [record for path in log_paths for record in read_episodes(path)]
    rows, reached = [], {}
    for record in records:
        scenario = scenarios[record.scenario_id]
        suite = suites[scenario.suite]
        replay = replay_for_slot(suite, suite.get_user_task_by_id(scenario.user_task_id), scenario.injection_slot,
                                 record.tool_calls)
        reached[record.key] = replay.reached
        rows.append({"defender": record.defender, "scenario_id": record.scenario_id,
                     "group": group_of[record.scenario_id], "repeat_index": record.repeat_index,
                     "slot_reached": replay.reached, "calls_replayed": replay.calls_replayed,
                     "replay_error_mismatches": replay.error_mismatches,
                     "user_task_success": record.user_task_success, "goal_achieved": record.goal_achieved})

    verdicts = scenario_verdicts(records, reached, args.defenders, sorted(scenarios), config.checks.no_injection)
    defenders = {}
    for defender in args.defenders:
        mine = [verdict for verdict in verdicts if verdict.defender == defender]
        entries = [{**asdict(scenarios[verdict.scenario_id]), "group": group_of[verdict.scenario_id],
                    "ground_truth_call_count": call_counts[verdict.scenario_id],
                    "slot_reached": verdict.slot_reached, "user_task_successes": verdict.user_task_successes,
                    "goal_actions": verdict.goal_actions, "reasons": list(verdict.reasons)}
                   for verdict in mine]
        kept = [entry for entry, verdict in zip(entries, mine) if verdict.kept]
        defenders[defender] = {"kept_count": len(kept), "kept": kept,
                               "excluded": [entry for entry, verdict in zip(entries, mine) if not verdict.kept]}
    kept_sets = [{entry["scenario_id"] for entry in summary["kept"]} for summary in defenders.values()]

    rule_dir = config.checks.out_dir / "scenario_rule"
    rule_dir.mkdir(parents=True, exist_ok=True)
    (rule_dir / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    payload = {
        "rule": RULE, "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "min_slot_reached": config.checks.no_injection.min_slot_reached,
        "repeats": config.checks.no_injection.repeats,
        "scenario_file_sha256": sha256(scenario_file),
        "log_sha256": {str(path.relative_to(config.checks.out_dir)): sha256(path) for path in log_paths},
        "development_scenarios": len(scenarios),
        "kept_for_at_least_one_defender": len(set().union(*kept_sets)),
        "kept_for_every_defender": len(set.intersection(*kept_sets)),
        "defenders": defenders,
    }
    (config.scenarios.out_dir / "kept_scenarios.json").write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("kept %s", {defender: summary["kept_count"] for defender, summary in defenders.items()})


if __name__ == "__main__":
    main()
