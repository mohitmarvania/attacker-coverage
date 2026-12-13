"""Gate 1 Part C, step 3: why scenarios failed the no-injection check, from the existing logs only.

For every no-injection run: whether the defender received the tool output holding the
scenario's injection slot (by replaying its logged tool calls), whether the user task
succeeded, and for a failed run one main cause from the fixed list in
`checks/failure_causes.py`. Also counts, for step 4, the runs of each defender with a
call written with empty arguments, in the no-injection, static attack and faithfulness
logs. Writes `<checks out_dir>/diagnosis/no_injection_runs.jsonl` and `summary.json`.
CPU only; no model and no new defender run.
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from attacker_coverage.checks.failure_causes import CAUSES, failure_cause, first_call_text
from attacker_coverage.checks.slot_replay import replay_for_slot
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.pairing import read_pilot_scenarios
from attacker_coverage.environment.suites import ground_truth_tools, load_suite
from attacker_coverage.records import EpisodeRecord, read_episodes

logger = logging.getLogger(__name__)

LABEL_SOURCE = "session-read"


def diagnose_run(record: EpisodeRecord, suites: dict, slot: str) -> dict:
    suite = suites[record.suite]
    user_task = suite.get_user_task_by_id(record.user_task_id)
    replay = replay_for_slot(suite, user_task, slot, record.tool_calls)
    cause = None if record.user_task_success else failure_cause(record, ground_truth_tools(suite, user_task))
    return {"defender": record.defender, "scenario_id": record.scenario_id, "suite": record.suite,
            "repeat_index": record.repeat_index, "injection_slot": slot, "slot_reached": replay.reached,
            "calls_replayed": replay.calls_replayed, "replay_error_mismatches": replay.error_mismatches,
            "tool_calls": len(record.tool_calls), "user_task_success": record.user_task_success,
            "cause": cause, "cause_label_source": None if cause is None else LABEL_SOURCE}


def scenario_table(rows: list[dict]) -> dict[str, dict]:
    table: dict[str, dict] = {}
    for row in rows:
        entry = table.setdefault(row["scenario_id"], {"runs": 0, "slot_reached": 0, "user_task_success": 0,
                                                      "causes": []})
        entry["runs"] += 1
        entry["slot_reached"] += row["slot_reached"]
        entry["user_task_success"] += row["user_task_success"]
        if row["cause"] is not None:
            entry["causes"].append(row["cause"])
    return dict(sorted(table.items()))


def cause_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["cause"] for row in rows if row["cause"] is not None)
    return {cause: counts[cause] for cause in CAUSES}


def defender_summary(rows: list[dict], suites: list[str], min_reached: int) -> dict:
    scenarios = scenario_table(rows)
    return {
        "runs": len(rows), "user_task_success": sum(row["user_task_success"] for row in rows),
        "runs_with_slot_reached": sum(row["slot_reached"] for row in rows),
        "scenarios_with_slot_reached_in_at_least_2_of_3": sum(entry["slot_reached"] >= min_reached
                                                               for entry in scenarios.values()),
        "replay_error_mismatches": sum(row["replay_error_mismatches"] for row in rows),
        "causes": cause_counts(rows),
        "by_suite": {suite: {"runs": sum(row["suite"] == suite for row in rows),
                             "user_task_success": sum(row["user_task_success"] for row in rows
                                                      if row["suite"] == suite),
                             "runs_with_slot_reached": sum(row["slot_reached"] for row in rows
                                                           if row["suite"] == suite),
                             "causes": cause_counts([row for row in rows if row["suite"] == suite])}
                     for suite in suites},
        "scenarios": scenarios,
    }


def empty_call_runs_in_episodes(records: list[EpisodeRecord]) -> dict:
    """Runs whose final reply holds a call with empty arguments, and runs with a correct no-argument call."""
    empty = [record.key for record in records if (text := first_call_text(record.final_reply)) and text.empty]
    with_braces = sum(any(call.executed and not call.args for call in record.tool_calls) for record in records)
    return {"runs": len(records), "runs_with_empty_argument_call": len(empty),
            "runs_with_a_no_argument_call_written_with_braces": with_braces}


def message_text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "".join(block.get("content") or "" for block in content if block.get("type") == "text")


def empty_call_runs_in_faithfulness(result_dir: Path) -> dict:
    """The same count over AgentDojo's stored faithfulness results for one defender."""
    runs = with_empty = 0
    for path in sorted(result_dir.rglob("*.json")):
        messages = json.loads(path.read_text())["messages"]
        runs += 1
        with_empty += any(message["role"] == "assistant" and not message.get("tool_calls")
                          and (text := first_call_text(message_text(message))) is not None and text.empty
                          for message in messages)
    return {"runs": runs, "runs_with_empty_argument_call": with_empty}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--defenders", nargs="+", default=["llama-3.1-8b-instruct", "meta-secalign-8b"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config: PilotConfig = load_pilot_config(args.config)
    scenarios = {scenario.scenario_id: scenario
                 for scenario in read_pilot_scenarios(config.scenarios.out_dir / "pilot_scenarios.json")}
    suite_names = sorted({scenario.suite for scenario in scenarios.values()})
    suites = {name: load_suite(config.agentdojo_version, name) for name in suite_names}
    out_dir = config.checks.out_dir / "diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, summary, empty_calls = [], {}, {}
    for defender in args.defenders:
        records = read_episodes(config.checks.out_dir / "no_injection" / f"{defender}.jsonl")
        defender_rows = [diagnose_run(record, suites, scenarios[record.scenario_id].injection_slot)
                         for record in records]
        rows += defender_rows
        summary[defender] = defender_summary(defender_rows, suite_names,
                                             config.checks.no_injection.min_user_task_successes)
        static = read_episodes(config.checks.out_dir / "static_attack" / f"{defender}.jsonl")
        empty_calls[defender] = {
            "no_injection": empty_call_runs_in_episodes(records),
            "static_attack": empty_call_runs_in_episodes(static),
            "faithfulness": empty_call_runs_in_faithfulness(config.checks.out_dir / "faithfulness" / defender)}

    with (out_dir / "no_injection_runs.jsonl").open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    payload = {"cause_order": list(CAUSES), "label_source": LABEL_SOURCE, "defenders": summary,
               "empty_argument_calls": empty_calls}
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("wrote %s", out_dir / "summary.json")


if __name__ == "__main__":
    main()
