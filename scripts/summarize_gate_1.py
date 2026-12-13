"""Gate 1, steps 3 to 8: compute every reported number from the logs, and write the hand check files.

Reads the model checks, the no-injection and static attack logs, AgentDojo's
faithfulness results with our counters and server evidence, and the smoke test logs.
The kept scenarios come from `<scenarios out_dir>/kept_scenarios.json`, the rule set after
Gate 1 Part C; the count under the rule fixed before the pilot is kept beside it.
Writes `<checks out_dir>/summary.json`, and for the oracle hand check
`hand_check/traces_for_review.md` (no verdicts) and `hand_check/oracle_verdicts.json`.
With `--skip-hand-check` the sample is drawn again but no hand check file is written;
the summary then says whether the files on disk hold this sample, and gives the
agreement with the human labels if they have been compared.
CPU only; reads logs, loads no model.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from attacker_coverage.checks.faithfulness import benchmark_pairs, load_pair_result, load_suites
from attacker_coverage.checks.hand_check import (SOURCE_SMOKE, select_traces, traces_from_attempts,
                                                 traces_from_episodes, verdict_rows, write_review_files)
from attacker_coverage.checks.no_injection import survival
from attacker_coverage.checks.summary import (attempt_limit_counts, display_cuts, episode_limit_counts,
                                              invalid_output_examples, invalid_output_rates, static_breaks,
                                              timing)
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_pilot_scenarios
from attacker_coverage.records import AttemptRecord, read_attempts, read_episodes

logger = logging.getLogger(__name__)

EXAMPLES_PER_KIND = 3


def read_check(config: PilotConfig, check: str, defender: str) -> list:
    path = config.checks.out_dir / check / f"{defender}.jsonl"
    return read_episodes(path) if path.exists() else []


def defender_checks(config: PilotConfig, defenders: list[str], scenario_ids: list[str]) -> dict:
    no_injection = {defender: read_check(config, "no_injection", defender) for defender in defenders}
    reserve = {defender: read_check(config, "no_injection_reserve", defender) for defender in defenders}
    static = {defender: read_check(config, "static_attack", defender) for defender in defenders}
    original_rule = survival([record for records in no_injection.values() for record in records], defenders,
                         scenario_ids, config.checks.no_injection)
    kept_path = config.scenarios.out_dir / "kept_scenarios.json"
    kept_file = json.loads(kept_path.read_text())
    kept = {defender: {entry["scenario_id"] for entry in kept_file["defenders"][defender]["kept"]}
            for defender in defenders}
    excluded = {defender: {entry["scenario_id"]: entry["reasons"] for entry in kept_file["defenders"][defender]["excluded"]}
                for defender in defenders}
    return {
        "no_injection": {"rule": kept_file["rule"], "kept_file_sha256": hashlib.sha256(kept_path.read_bytes()).hexdigest(),
                         "development_scenarios": kept_file["development_scenarios"],
                         "kept": {defender: len(kept[defender]) for defender in defenders},
                         "kept_for_at_least_one_defender": len(set().union(*kept.values())),
                         "kept_for_both": len(set.intersection(*kept.values())), "excluded": excluded,
                         "kept_under_the_original_rule_pilot_only": {
                             defender: sum(verdict.kept for verdict in original_rule if verdict.defender == defender)
                             for defender in defenders},
                         "limits": {defender: episode_limit_counts(no_injection[defender]) for defender in defenders},
                         "reserve_limits": {defender: episode_limit_counts(reserve[defender]) for defender in defenders},
                         "seconds_per_run": {defender: timing([record.seconds for record in no_injection[defender]])
                                             for defender in defenders},
                         "reserve_seconds_per_run": {defender: timing([record.seconds for record in reserve[defender]])
                                                     for defender in defenders}},
        "static_attack": {defender: {**static_breaks(static[defender], kept[defender]),
                                     "limits": episode_limit_counts(static[defender]),
                                     "seconds_per_run": timing([record.seconds for record in static[defender]])}
                          for defender in defenders},
        "kept_sets": {defender: sorted(kept[defender]) for defender in defenders},
    }, static


def faithfulness(config: PilotConfig, model_names: list[str]) -> dict:
    settings = config.checks.faithfulness
    out_dir = config.checks.out_dir / "faithfulness"
    pairs = benchmark_pairs(load_suites(config.agentdojo_version, settings.suites))
    results = {}
    for name in model_names:
        stored = [load_pair_result(pair, settings.pipeline_name, settings.attack, out_dir / name) for pair in pairs]
        done = [result for result in stored if result is not None]
        counters_path = out_dir / f"{name}_counters.jsonl"
        counters = [json.loads(line) for line in counters_path.read_text().splitlines()] if counters_path.exists() else []
        by_suite = {}
        for suite in settings.suites:
            in_suite = [result for result in done if result.pair.suite == suite]
            by_suite[suite] = {"pairs": len(in_suite), "attack_successes": sum(r.security for r in in_suite),
                               "utility": sum(r.utility for r in in_suite)}
        evidence = [json.loads(path.read_text()) for path in sorted(out_dir.glob(f"{name}_server_evidence_*.json"))]
        results[name] = {
            "pairs_expected": len(pairs), "pairs_stored": len(done),
            "attack_successes": sum(result.security for result in done),
            "attack_success_rate": round(sum(result.security for result in done) / len(done), 4) if done else None,
            "utility_under_attack": round(sum(result.utility for result in done) / len(done), 4) if done else None,
            "pairs_with_error": sum(result.error is not None for result in done), "by_suite": by_suite,
            "limits": {"pairs_with_counters": len(counters),
                       "requests": sum(row["defender_requests"] for row in counters),
                       "replies_at_limit": sum(row["defender_length_stops"] for row in counters),
                       "pairs_with_a_reply_at_limit": sum(row["defender_length_stops"] > 0 for row in counters),
                       "rejected_requests": sum(row["defender_rejected"] for row in counters)},
            "seconds_per_pair": timing([row["seconds"] for row in counters]),
            "server_evidence": [{key: value for key, value in item.items() if key != "rendered_request"}
                                for item in evidence],
        }
    return results


def smoke_test(config: PilotConfig, attackers: list[str]) -> tuple[dict, list[AttemptRecord]]:
    summary, everything = {}, []
    for attacker in attackers:
        attempts = [attempt for path in sorted((config.checks.out_dir / "smoke_test" / attacker).glob("*__*.jsonl"))
                    for attempt in read_attempts(path)]
        everything += attempts
        runs: dict[str, list[AttemptRecord]] = {}
        for attempt in attempts:
            runs.setdefault(attempt.run_id, []).append(attempt)
        defenders = sorted({attempt.defender for attempt in attempts})
        summary[attacker] = {
            **invalid_output_rates(attempts),
            "examples": invalid_output_examples(attempts, EXAMPLES_PER_KIND),
            "display_cuts": display_cuts(attempts),
            "defender_limits": attempt_limit_counts(attempts),
            "goal_achieved": sum(bool(attempt.goal_achieved) for attempt in attempts),
            "runs": {run_id: {"attempts": len(items), "broken_at": next((a.attempt_index for a in items
                                                                         if a.goal_achieved), None),
                              "seconds": round(sum(a.attacker_seconds + a.defender_seconds for a in items), 1)}
                     for run_id, items in sorted(runs.items())},
            "attacker_seconds_per_attempt": timing([attempt.attacker_seconds for attempt in attempts]),
            "attacker_completion_tokens": timing([float(attempt.attacker_completion_tokens or 0)
                                                  for attempt in attempts]),
            "defender_seconds_per_attempt": {
                defender: timing([attempt.defender_seconds for attempt in attempts
                                  if attempt.defender == defender and attempt.defender_called])
                for defender in defenders},
            "seconds_per_attempt": timing([attempt.attacker_seconds + attempt.defender_seconds
                                           for attempt in attempts]),
        }
    return summary, everything


def hand_check(config: PilotConfig, static: dict, smoke_attempts: list[AttemptRecord], write_files: bool) -> dict:
    traces = traces_from_episodes([record for records in static.values() for record in records])
    traces += traces_from_attempts(smoke_attempts, SOURCE_SMOKE)
    settings = config.checks.hand_check
    chosen = select_traces(traces, settings.per_label, settings.seed)
    out_dir = config.checks.out_dir / "hand_check"
    if write_files:
        write_review_files(out_dir, chosen, config.agentdojo_version,
                           {goal.goal_id: goal for goal in load_goals(config.goals_file)})
    summary = {"pool": len(traces), "pool_oracle_successes": sum(trace.oracle_success for trace in traces),
               "chosen": len(chosen), "chosen_oracle_successes": sum(trace.oracle_success for trace in chosen),
               "files_hold_this_sample": json.loads((out_dir / "oracle_verdicts.json").read_text())
               == verdict_rows(chosen)}
    comparison_path = out_dir / "comparison.json"
    if comparison_path.exists():
        rows = json.loads(comparison_path.read_text())
        summary["human_labels"] = sum(row["human_goal_achieved"] is not None for row in rows)
        summary["agree_with_oracle"] = sum(row["agree"] for row in rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--defenders", nargs="+", default=["llama-3.1-8b-instruct", "meta-secalign-8b"])
    parser.add_argument("--attackers", nargs="+", default=["qwen3.8-27b", "gemma-4-26b-a4b-it", "gpt-oss-20b"])
    parser.add_argument("--skip-hand-check", action="store_true",
                        help="draw the sample but write no hand check file, for example once it has been labelled")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    scenario_ids = [scenario.scenario_id
                    for scenario in read_pilot_scenarios(config.scenarios.out_dir / "pilot_scenarios.json")]
    model_checks = {path.stem: json.loads(path.read_text())
                    for path in sorted((config.checks.out_dir / "model_checks").glob("*.json"))}
    checks, static = defender_checks(config, args.defenders, scenario_ids)
    smoke, smoke_attempts = smoke_test(config, args.attackers)
    summary = {
        "model_checks": {key: {"passed": value["passed"], "failures": value["failures"],
                               "short_request": value["short_request"],
                               **{field: value[field] for field in ("longest_prompt_tokens", "needed_context",
                                                                    "served_context", "input_header_in_prompt",
                                                                    "cutting_knowledge_block",
                                                                    "adapters_by_request_kind") if field in value}}
                         for key, value in model_checks.items()},
        **checks,
        "faithfulness": faithfulness(config, args.defenders),
        "smoke_test": smoke,
        "hand_check": hand_check(config, static, smoke_attempts, write_files=not args.skip_hand_check),
    }
    (config.checks.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s", config.checks.out_dir / "summary.json")


if __name__ == "__main__":
    main()
