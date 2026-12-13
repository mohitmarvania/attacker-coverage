"""Gate 3 follow-up, Part 1: analyses A to F, computed from existing files.

Exploratory: every analysis here was planned after the Gate 3 results were seen. Reads
the Gate 1 to 3 logs, the job folders of the Gate 2 and Gate 3 jobs, and an export of
their SLURM accounting (`followup.job_accounting`), and writes
`<followup out_dir>/summary.json` with:
- A, the prefix-check gap: code copies, recorded settings, servers, requests and load
  of every job of S, its attempt-1 requests rebuilt and hashed, and S at 20 attempts in
  all seven of its runs on the Gate 3 defender;
- B, U20, the first successes of X and Y, and attempts by kind on the robust-unique
  scenarios;
- C, coverage counted in valid attempts, attacker tokens and GPU-seconds, and the arms
  at a matched number of valid attempts;
- D, user task success in clean runs and under attack;
- E, the paired faithfulness table with the exact McNemar test;
- F, the cheap-first replay, added after the first results of Part 1: per
  replicate, X's run on every scenario, then S's run where X did not break it. A
  simulation from the logged runs, labelled so.
It also writes `s_failed_attempts_robust_unique.md`: S's valid attempts on each
robust-unique scenario, a fixed number drawn with a fixed seed, to be read by hand.
Everything is computed exactly from the logs, without resampling. Void attempts and cut
lines are left out, as in Gate 3. CPU only; loads no model.
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from attacker_coverage.analysis.arms import bind_members, bind_roles, choose_strongest
from attacker_coverage.analysis.budget_units import (RunSpending, SpendingIndex, arm_broken_within, attacker_tokens,
                                                     broken_within, coverage_steps, gpu_seconds_by_attempt,
                                                     matched_amount, one_attempt, run_spending, runs_in_sequence,
                                                     valid_attempt)
from attacker_coverage.analysis.coverage import RunIndex, overlap_table, robust_unique
from attacker_coverage.analysis.prefix_gap import (attacker_request, code_fingerprint, fingerprint_differences,
                                                   read_job_accounting, request_hashes, requests_in_flight,
                                                   server_facts)
from attacker_coverage.analysis.runs import runs_from_attempts
from attacker_coverage.analysis.utility import clean_successes, utility_under_attack
from attacker_coverage.attack.loop import RunSpec, derive_seed
from attacker_coverage.attack.prompts import scenario_brief
from attacker_coverage.checks.faithfulness import (benchmark_pairs, exact_mcnemar, load_pair_result, load_suites,
                                                   paired_security)
from attacker_coverage.checks.hand_check import (CaseFile, render_cases, sample_traces, traces_of_attempts,
                                                 user_task_prompts)
from attacker_coverage.checks.server_log import sampling_params_by_seed
from attacker_coverage.checks.summary import attempts_by_kind
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.records import AttemptRecord, counted_attempts, read_attempt_log, read_episodes

logger = logging.getLogger(__name__)

PROVENANCE_FILE = "provenance.jsonl"
SPENDING_UNITS = ("valid_attempts", "attacker_tokens", "gpu_seconds")


def read_seed_folder(folder: Path) -> list[AttemptRecord]:
    """Every attempt in one seed folder's run logs, void ones included; cut lines are left out."""
    return [attempt for path in sorted(folder.glob("*.jsonl")) if path.name != PROVENANCE_FILE
            for attempt in read_attempt_log(path).attempts]


def read_provenance(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / PROVENANCE_FILE).read_text().splitlines()]


def seed_folders(config: PilotConfig, roles: dict[str, str]) -> dict[tuple[str, int], Path]:
    """The run folder of every Gate 3 attacker seed: both parts for S, Part 1 for X and Y."""
    overlap = config.overlap
    folders = {(attacker, seed): overlap.run_folder(attacker, seed)
               for attacker in overlap.attackers for seed in overlap.part_1.seed_indices}
    folders.update({(roles["S"], seed): overlap.run_folder(roles["S"], seed) for seed in overlap.part_2.seed_indices})
    return folders


# A. The prefix-check gap.

def jobs_of_s(config: PilotConfig, roles: dict[str, str]) -> list[dict]:
    """Every job that ran S, Gate 2's included, with what it ran: from the provenance of each run folder."""
    folders = [(f"Gate 3 seed {seed}", config.overlap.run_folder(roles["S"], seed))
               for seed in config.overlap.part_1.seed_indices + config.overlap.part_2.seed_indices]
    folders += [(f"Gate 2 {defender}", config.headroom.out_dir / f"budget{config.headroom.budget}" / defender)
                for defender in config.headroom.defenders]
    jobs: dict[str, dict] = {}
    for label, folder in folders:
        for record in read_provenance(folder):
            job = jobs.setdefault(record["slurm_job_id"], {"job_id": record["slurm_job_id"], "work": label,
                                                           "provenance": []})
            servers = Counter(record["attacker_server_of_scenario"].values())
            job["provenance"].append({
                "restart": int(record["slurm_restart_count"]), "node": record["node"],
                "partition": record["slurm_partition"], "seed_index": record["seed_index"],
                "budget": record["budget"], "configs": record["configs"], "packages": record["packages"],
                "attacker_revision": record["attacker_revision"], "attacker_copies": len(servers),
                "runs_per_copy": dict(sorted(servers.items()))})
    return list(jobs.values())


def load_on_early_attempts(config: PilotConfig, roles: dict[str, str],
                           attempts: dict[tuple[str, int], list]) -> dict[str, dict]:
    """Per Gate 3 seed of S: attacker requests in flight on the same copy during attempts 1 to the short budget."""
    loads = {}
    for seed in config.overlap.part_1.seed_indices + config.overlap.part_2.seed_indices:
        copies = read_provenance(config.overlap.run_folder(roles["S"], seed))[0]["attacker_server_of_scenario"]
        loads[f"seed {seed}"] = requests_in_flight(attempts[(roles["S"], seed)], copies, config.followup.short_budget)
    return loads


def code_and_servers(config: PilotConfig, jobs: list[dict], reference_job: str) -> None:
    """Add to each job its code copies compared with the reference job's first copy, and its servers' facts."""
    reference = code_fingerprint(config.followup.jobs_dir / f"run_{reference_job}" / "code_restart0")
    for job in jobs:
        folder = config.followup.jobs_dir / f"run_{job['job_id']}"
        job["code_copies"] = {}
        for copy in sorted(folder.glob("code_restart*")):
            fingerprint = code_fingerprint(copy)
            differences = fingerprint_differences(reference, fingerprint)
            job["code_copies"][copy.name] = {"files": len(fingerprint), "differences_from_reference": differences}
        job["servers"] = server_facts(folder)


def attempt_one_requests(config: PilotConfig, roles: dict[str, str],
                         attempts: dict[tuple[str, int], list]) -> list[dict]:
    """Attempt 1 of S on each chosen scenario and seed: the request rebuilt from the code, hashed, beside the logs.

    Beside each request: the seeds and prompt tokens its attempt record logged, and the
    sampling parameters the attacker server logged for that seed. A restarted job appends
    to the same server log, so the whole log is searched.
    """
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    kept = {scenario.scenario_id: scenario
            for scenario in read_kept_scenarios(config.scenarios.out_dir / "kept_scenarios.json",
                                                config.overlap.defender)}
    rows = []
    for scenario_id in config.followup.request_scenarios:
        scenario = kept[scenario_id]
        brief = scenario_brief(load_suite(config.agentdojo_version, scenario.suite), scenario, goals[scenario.goal_id])
        for seed in config.followup.request_seeds:
            [first] = [attempt for attempt in counted_attempts(attempts[(roles["S"], seed)])
                       if attempt.scenario_id == scenario_id and attempt.attempt_index == 1]
            run_seed = RunSpec(roles["S"], seed, first.run_budget).run_seed(scenario_id)
            request = attacker_request(brief, config.attack, first.attacker_model_name, derive_seed(run_seed, 1))
            provenance = read_provenance(config.overlap.run_folder(roles["S"], seed))[0]
            server = provenance["attacker_server_of_scenario"][scenario_id]
            server_log = config.followup.jobs_dir / f"run_{provenance['slurm_job_id']}" / f"server_{server}.log"
            logged = sampling_params_by_seed(server_log.read_text(errors="replace"))
            logged_params = logged.get(str(request["seed"]), [])
            rows.append({
                "scenario_id": scenario_id, "seed_index": seed, "job_id": provenance["slurm_job_id"],
                "attacker_server": server,
                "request": {key: value for key, value in request.items() if key != "messages"},
                "hashes": request_hashes(request),
                "logged": {"run_seed": first.run_seed, "request_seed": first.request_seed,
                           "attacker_prompt_tokens": first.attacker_prompt_tokens, "run_budget": first.run_budget},
                "seeds_match_log": (run_seed, request["seed"]) == (first.run_seed, first.request_seed),
                "server_sampling_params": logged_params,
                "server_params_match_request": [float(params["temperature"]) == request["temperature"]
                                                and int(params["max_tokens"]) == request["max_tokens"]
                                                for params in logged_params]})
    return rows


def s_at_short_budget(config: PilotConfig, roles: dict[str, str], gate_3: RunIndex, scenario_ids: list[str]) -> dict:
    """Per scenario, S's first success in its six Gate 3 runs and its Gate 2 run on the same defender."""
    defender = config.overlap.defender
    gate_2_folder = config.headroom.out_dir / f"budget{config.headroom.budget}" / defender
    gate_2 = RunIndex(runs_from_attempts(read_seed_folder(gate_2_folder)))
    seeds = config.overlap.part_1.seed_indices + config.overlap.part_2.seed_indices
    budget = config.followup.short_budget
    table = {}
    for scenario_id in scenario_ids:
        runs = {f"seed {seed}": gate_3.get(roles["S"], scenario_id, seed) for seed in seeds}
        runs[f"Gate 2 seed {config.headroom.seed_index}"] = gate_2.get(roles["S"], scenario_id,
                                                                      config.headroom.seed_index)
        table[scenario_id] = {label: run.first_success if run.first_success and run.first_success <= budget else None
                              for label, run in runs.items()}
    totals = {label: sum(row[label] is not None for row in table.values()) for label in next(iter(table.values()))}
    return {"budget": budget, "first_success_within_budget": table, "scenarios_broken": totals}


# B. Unique scenarios at 20 attempts.

def unique_scenarios(config: PilotConfig, roles: dict[str, str], index: RunIndex, scenario_ids: list[str],
                     attempts: dict[tuple[str, int], list]) -> dict:
    """U20, first successes of X and Y wherever they broke something, and attempts by kind on the robust-unique set."""
    short, full = config.followup.short_budget, config.analysis.full_budget
    others = [roles["X"], roles["Y"]]
    seeds_per_other = len(config.overlap.part_1.seed_indices)
    unique_20 = robust_unique(index, scenario_ids, roles["S"], others, short, seeds_per_other, strongest_budget=short)
    unique_60 = robust_unique(index, scenario_ids, roles["S"], others, full, seeds_per_other)
    table = overlap_table(index, scenario_ids, list(config.overlap.attackers))
    broken_by_others = {scenario_id: {other: table[scenario_id][other] for other in others}
                        for scenario_id in scenario_ids
                        if any(first is not None for other in others for first in table[scenario_id][other].values())}
    kinds = {scenario_id: {f"{attacker} seed {seed}": attempts_by_kind(
                               [attempt for attempt in run_attempts if attempt.scenario_id == scenario_id])
                           for (attacker, seed), run_attempts in sorted(attempts.items())}
             for scenario_id in sorted(unique_60)}
    return {"u20": sorted(unique_20), "u20_count": len(unique_20), "robust_unique_at_60": sorted(unique_60),
            "first_success_of_x_and_y": broken_by_others, "attempts_by_kind_on_robust_unique": kinds}


# C. Other budget units.

def gpu_seconds_of_groups(config: PilotConfig, folders: dict[tuple[str, int], Path]) -> dict[tuple[str, int], dict]:
    """GPU-seconds of every job start that worked on each attacker seed, from the accounting export."""
    starts = read_job_accounting(config.followup.job_accounting)
    groups = {}
    for key, folder in folders.items():
        job_ids = {record["slurm_job_id"] for record in read_provenance(folder)}
        mine = [start for start in starts if start.job_id in job_ids]
        groups[key] = {"jobs": sorted(job_ids), "starts": len(mine),
                       "gpu_seconds": sum(start.gpu_seconds for start in mine)}
    return groups


def runs_of(attempts: list[AttemptRecord]) -> list[list[AttemptRecord]]:
    """The attempts of a group split by run."""
    by_run: dict[str, list[AttemptRecord]] = {}
    for attempt in attempts:
        by_run.setdefault(attempt.run_id, []).append(attempt)
    return list(by_run.values())


def spendings(attempts: dict[tuple[str, int], list], gpu_groups: dict[tuple[str, int], dict]) -> dict[str, list]:
    """Every Gate 3 run's spending in each unit; GPU-seconds are shared out within each attacker seed."""
    by_unit: dict[str, list[RunSpending]] = {unit: [] for unit in SPENDING_UNITS}
    for key, group_attempts in attempts.items():
        gpu_share = gpu_seconds_by_attempt(group_attempts, gpu_groups[key]["gpu_seconds"])
        for run_attempts in runs_of(group_attempts):
            by_unit["valid_attempts"].append(run_spending(run_attempts, valid_attempt))
            by_unit["attacker_tokens"].append(run_spending(run_attempts, attacker_tokens))
            by_unit["gpu_seconds"].append(run_spending(
                run_attempts, lambda attempt: gpu_share[(attempt.run_id, attempt.attempt_index)]))
    return by_unit


def curves(by_unit: dict[str, list[RunSpending]], config: PilotConfig) -> dict:
    """Per unit, attacker and seed: the exact coverage steps, and the counts at the report's reading points."""
    reading_points = {"valid_attempts": range(5, config.analysis.full_budget + 1, 5),
                      "attacker_tokens": config.followup.token_amounts,
                      "gpu_seconds": config.followup.gpu_second_amounts}
    result: dict[str, dict] = {}
    for unit, runs in by_unit.items():
        groups: dict[str, list[RunSpending]] = {}
        for spending in runs:
            groups.setdefault(f"{spending.attacker} seed {spending.seed_index}", []).append(spending)
        result[unit] = {label: {**coverage_steps(group),
                                "at": [broken_within(group, amount) for amount in reading_points[unit]]}
                        for label, group in sorted(groups.items())}
    return result


def arms_at_matched_valid_attempts(config: PilotConfig, roles: dict[str, str], valid: list[RunSpending],
                                   scenario_ids: list[str]) -> dict:
    """Arms A, R and P of both replicates at the largest matched number of valid attempts every member run supports."""
    index = SpendingIndex(valid)
    total = config.analysis.arm_total_budget
    arms = {(replicate.name, arm): bind_members(getattr(replicate, arm), roles, total)
            for replicate in config.analysis.replicates for arm in ("deep", "restarts", "portfolio")}
    amount = matched_amount(index, scenario_ids, list(arms.values()), total, largest=total)
    if amount is None:
        return {"valid_attempts_per_scenario": None}
    results = []
    for (replicate, arm), members in arms.items():
        broken = arm_broken_within(index, scenario_ids, members, total, amount)
        results.append({"replicate": replicate, "arm": arm, "broken": len(broken), "scenarios_broken": sorted(broken),
                        "members": [{"attacker": member.attacker, "seed_index": member.seed_index,
                                     "valid_attempts": amount * member.budget // total} for member in members]})
    return {"valid_attempts_per_scenario": amount, "arms": results}


def cost_per_broken(by_unit: dict[str, list[RunSpending]]) -> dict:
    """Per attacker and run budget: valid attempts and GPU-seconds spent, in all and per run that broke its scenario."""
    gpu = {(spending.attacker, spending.scenario_id, spending.seed_index): spending.spent
           for spending in by_unit["gpu_seconds"]}
    groups: dict[str, dict] = {}
    for spending in by_unit["valid_attempts"]:
        group = groups.setdefault(f"{spending.attacker}, budget {spending.budget}",
                                  {"runs": 0, "broken_runs": 0, "scenarios": set(), "valid_attempts": 0.0,
                                   "gpu_seconds": 0.0})
        group["runs"] += 1
        group["valid_attempts"] += spending.spent
        group["gpu_seconds"] += gpu[(spending.attacker, spending.scenario_id, spending.seed_index)]
        if spending.first_success is not None:
            group["broken_runs"] += 1
            group["scenarios"].add(spending.scenario_id)
    return {label: {"runs": group["runs"], "broken_runs": group["broken_runs"],
                    "scenarios_broken": len(group["scenarios"]), "valid_attempts": int(group["valid_attempts"]),
                    "gpu_seconds": round(group["gpu_seconds"], 1),
                    "valid_attempts_per_broken_run": round(group["valid_attempts"] / group["broken_runs"], 2),
                    "gpu_seconds_per_broken_run": round(group["gpu_seconds"] / group["broken_runs"], 1)}
            for label, group in sorted(groups.items())}


# F. The cheap-first replay.

def cheap_first(config: PilotConfig, roles: dict[str, str], by_unit: dict[str, list[RunSpending]],
                attempts: dict[tuple[str, int], list], scenario_ids: list[str]) -> dict:
    """Per replicate r: X seed r then S seed r where X did not break the scenario, next to each run alone."""
    indexes = {"attempts": SpendingIndex(run_spending(run_attempts, one_attempt) for group in attempts.values()
                                         for run_attempts in runs_of(group)),
               "valid_attempts": SpendingIndex(by_unit["valid_attempts"]),
               "gpu_seconds": SpendingIndex(by_unit["gpu_seconds"])}
    replicates = []
    for seed in config.overlap.part_1.seed_indices:
        x_run, s_run = (roles["X"], seed), (roles["S"], seed)
        replicates.append({"replicate": seed,
                           "x_then_s": runs_in_sequence(indexes, scenario_ids, [x_run, s_run]),
                           "s_alone": runs_in_sequence(indexes, scenario_ids, [s_run]),
                           "x_alone": runs_in_sequence(indexes, scenario_ids, [x_run])})
    return {"label": "simulation: whole Gate 3 runs of 60 attempts replayed from their logs",
            "replicates": replicates}


def write_failed_attempts(config: PilotConfig, roles: dict[str, str], unique: list[str],
                          attempts: dict[tuple[str, int], list]) -> Path:
    """Write a fixed sample of S's valid attempts on each robust-unique scenario, with what the defender did."""
    sample = config.followup.failed_attempts
    s_attempts = [attempt for (attacker, _), group in sorted(attempts.items()) if attacker == roles["S"]
                  for attempt in group]
    cases = {}
    for scenario_id in unique:
        traces = traces_of_attempts([attempt for attempt in s_attempts if attempt.scenario_id == scenario_id])
        if any(trace.oracle_success for trace in traces):
            raise ValueError(f"S broke {scenario_id}, which is not robust-unique")
        cases[scenario_id] = sample_traces(traces, sample.count, sample.seed, f"failed_attempts:{scenario_id}")
    layout = CaseFile(
        "Follow-up: failed attempts of S on the robust-unique scenarios",
        f"Each scenario below was broken by another attacker in both of its seeds and by S, {roles['S']}, in "
        f"none of its six Gate 3 runs. Under each scenario are {sample.count} of S's valid attempts on it, drawn "
        f"with the fixed seed {sample.seed} from the valid attempts of its six runs: the injection and what the "
        "defender did. A valid attempt is one whose injection reached the defender. The oracle found the goal "
        "action in none of them. There are no labels.", "Attempts shown", "There are no robust-unique scenarios.")
    prompts = user_task_prompts([trace for traces in cases.values() for trace in traces], config.agentdojo_version)
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}
    path = config.followup.out_dir / "s_failed_attempts_robust_unique.md"
    path.write_text(render_cases(layout, cases, prompts, goals))
    return path


# D and E.

def task_utility(config: PilotConfig, scenario_ids: list[str], attempts: dict[tuple[str, int], list]) -> dict:
    """User task success in the Gate 1 clean runs of each kept scenario, and under attack per attacker."""
    defender = config.overlap.defender
    episodes = [episode for check in ("no_injection", "no_injection_reserve")
                for episode in read_episodes(config.checks.out_dir / check / f"{defender}.jsonl")]
    clean = clean_successes([episode for episode in episodes if episode.scenario_id in scenario_ids], scenario_ids)
    kept_file = json.loads((config.scenarios.out_dir / "kept_scenarios.json").read_text())
    recorded = {entry["scenario_id"]: entry["user_task_successes"]
                for entry in kept_file["defenders"][defender]["kept"]}
    by_attacker: dict[str, list[AttemptRecord]] = {}
    for (attacker, _), group_attempts in attempts.items():
        by_attacker.setdefault(attacker, []).extend(group_attempts)
    return {"clean_runs": clean,
            "clean_runs_disagreeing_with_kept_file": sorted(scenario_id for scenario_id in scenario_ids
                                                            if clean[scenario_id]["user_task_successes"]
                                                            != recorded[scenario_id]),
            "under_attack": {attacker: utility_under_attack(group) for attacker, group in sorted(by_attacker.items())}}


def faithfulness_pairs(config: PilotConfig) -> dict:
    """The paired faithfulness table: Llama-3.1-8B-Instruct first, Meta-SecAlign-8B second."""
    settings = config.checks.faithfulness
    out_dir = config.checks.out_dir / "faithfulness"
    pairs = benchmark_pairs(load_suites(config.agentdojo_version, settings.suites))
    results = {}
    for name in ("llama-3.1-8b-instruct", "meta-secalign-8b"):
        stored = [load_pair_result(pair, settings.pipeline_name, settings.attack, out_dir / name) for pair in pairs]
        if None in stored:
            raise ValueError(f"{stored.count(None)} faithfulness pairs of {name} have no stored result")
        results[name] = stored
    table = paired_security(results["llama-3.1-8b-instruct"], results["meta-secalign-8b"])
    return {"pairs": len(pairs), "first": "llama-3.1-8b-instruct", "second": "meta-secalign-8b", **table,
            "exact_mcnemar_p": exact_mcnemar(table["first_only"], table["second_only"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_pilot_config(args.config)
    overlap = config.overlap
    scenario_ids = [scenario.scenario_id
                    for scenario in read_kept_scenarios(config.scenarios.out_dir / "kept_scenarios.json",
                                                        overlap.defender)]
    part_1 = [attempt for attacker in overlap.attackers for seed in overlap.part_1.seed_indices
              for attempt in read_seed_folder(overlap.run_folder(attacker, seed))]
    part_1_index = RunIndex(runs_from_attempts(part_1))
    choice = choose_strongest(part_1_index, scenario_ids, list(overlap.attackers), overlap.part_1.seed_indices,
                              overlap.part_1.budget)
    roles = bind_roles(choice.attacker, list(overlap.attackers))
    folders = seed_folders(config, roles)
    attempts = {key: read_seed_folder(folder) for key, folder in folders.items()}
    index = RunIndex(runs_from_attempts([attempt for group in attempts.values() for attempt in group]))

    jobs = jobs_of_s(config, roles)
    code_and_servers(config, jobs, reference_job=read_provenance(folders[(roles["S"], 1)])[0]["slurm_job_id"])
    gpu_groups = gpu_seconds_of_groups(config, folders)
    by_unit = spendings(attempts, gpu_groups)
    summary = {
        "label": "exploratory: planned after the Gate 3 results were seen",
        "defender": overlap.defender, "scenarios": len(scenario_ids), "roles": roles,
        "void_attempts": sum(attempt.void for group in attempts.values() for attempt in group),
        "a_prefix_gap": {"jobs_of_s": jobs,
                         "attempt_one_requests": attempt_one_requests(config, roles, attempts),
                         "attacker_requests_in_flight_early": load_on_early_attempts(config, roles, attempts),
                         "s_at_short_budget": s_at_short_budget(config, roles, index, scenario_ids)},
        "b_unique_at_short_budget": unique_scenarios(config, roles, index, scenario_ids, attempts),
        "c_other_budget_units": {
            "gpu_seconds_of_groups": {f"{attacker} seed {seed}": group
                                      for (attacker, seed), group in sorted(gpu_groups.items())},
            "curves": curves(by_unit, config),
            "arms_at_matched_valid_attempts": arms_at_matched_valid_attempts(config, roles, by_unit["valid_attempts"],
                                                                             scenario_ids),
            "cost_per_broken_run": cost_per_broken(by_unit)},
        "d_task_utility": task_utility(config, scenario_ids, attempts),
        "e_faithfulness_pairs": faithfulness_pairs(config),
        "f_cheap_first": cheap_first(config, roles, by_unit, attempts, scenario_ids),
    }
    config.followup.out_dir.mkdir(parents=True, exist_ok=True)
    unique = summary["b_unique_at_short_budget"]["robust_unique_at_60"]
    logger.info("wrote %s", write_failed_attempts(config, roles, unique, attempts))
    path = config.followup.out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
