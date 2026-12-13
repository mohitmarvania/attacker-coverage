"""Gate 3, steps 1 and 2: every attacker against the chosen defender on its kept scenarios.

The runs come in two parts. Part 1 (`--part 1 --attacker
<key>`): one attacker runs its Part 1 seeds (1 and 2, budget 60) on every kept scenario.
Part 2 (`--part 2`): S runs seeds 3 to 6 with a budget of 20. S is fixed from the Part 1
logs by the rule in analysis/arms.py, so the command refuses to start until every Part 1
run is complete, and checks that the attacker servers it is given serve S.

All runs of a command run at once and are given to the attacker's server copies in turn.
`--seed-index` limits a command to some of the part's seeds, so one attacker's runs can
be split over several jobs, each with its own defender server. Each run logs to
`<overlap out_dir>/<defender>/<attacker>/seed<k>/<scenario>.jsonl` and resumes from it,
so the same command can be run again after any stop. Before its first request the
command reads every log it will resume and stops with the reason if one cannot be read
(part of the job's startup check). Run inside slurm/serve_and_run.sh with the defender's
server and every attacker copy named in `--attacker-servers`. On SIGUSR1 no run starts a
new attempt, and the script exits with STOPPED_EARLY once the attempts in progress are
logged.

With `--status` the script only reads the logs. It prints the state of the runs of both
parts and, once Part 1 is complete, S. It starts nothing, and exits with 1 if a log
cannot be read.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from attacker_coverage.analysis.arms import StrongestChoice, choose_strongest
from attacker_coverage.analysis.coverage import RunIndex
from attacker_coverage.analysis.runs import log_status, runs_from_logs, status_lines
from attacker_coverage.attack.loop import STOPPED_EARLY, PlannedRun, RunSpec, defender_targets, run_batch
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.models.attacker import attacker_clients
from attacker_coverage.models.serving import load_serving_config
from attacker_coverage.provenance import append_provenance, run_provenance
from attacker_coverage.records import Scenario

logger = logging.getLogger(__name__)


def kept_scenarios(config: PilotConfig) -> list[Scenario]:
    return read_kept_scenarios(config.scenarios.out_dir / "kept_scenarios.json", config.overlap.defender)


def part_logs(config: PilotConfig, part: int, attacker: str) -> dict[str, Path]:
    """Every log of one attacker's runs in one part, named seed by scenario."""
    overlap = config.overlap
    return {f"seed{seed} {scenario.scenario_id}": overlap.log_path(attacker, seed, scenario.scenario_id)
            for seed in overlap.part(part).seed_indices for scenario in kept_scenarios(config)}


def part_1_unfinished(config: PilotConfig) -> list[str]:
    """Every Part 1 run that is not complete, with its state."""
    unfinished = []
    for attacker in config.overlap.attackers:
        for name, path in part_logs(config, 1, attacker).items():
            status = log_status(path)
            if status.state != "complete":
                unfinished.append(f"{attacker} {name}: {status.text}")
    return unfinished


def strongest(config: PilotConfig) -> StrongestChoice:
    """S, fixed from the complete Part 1 runs of every attacker."""
    overlap = config.overlap
    paths = [path for attacker in overlap.attackers for path in part_logs(config, 1, attacker).values()]
    index = RunIndex(runs_from_logs(paths))
    return choose_strongest(index, [scenario.scenario_id for scenario in kept_scenarios(config)],
                            list(overlap.attackers), overlap.part_1.seed_indices, overlap.part_1.budget)


def print_status(config: PilotConfig) -> bool:
    """Print the state of every Gate 3 run from the logs alone; return False if a log cannot be read."""
    overlap = config.overlap
    readable = True
    print(f"Gate 3 against {overlap.defender}, {overlap.out_dir / overlap.defender}")
    for attacker in overlap.attackers:
        print(f"Part 1, {attacker}")
        lines, counts = status_lines(part_logs(config, 1, attacker))
        print("\n".join(lines))
        readable = readable and not counts["unreadable"]
    if part_1_unfinished(config):
        print("Part 2 waits for S, which is fixed once every Part 1 run is complete")
        return readable
    choice = strongest(config)
    print(f"S is {choice.attacker} ({choice.rule}); scenarios broken at the full budget, summed over seeds: "
          f"{choice.broken_at_full_budget}; area: {choice.area}")
    print(f"Part 2, {choice.attacker}")
    lines, counts = status_lines(part_logs(config, 2, choice.attacker))
    print("\n".join(lines))
    return readable and not counts["unreadable"]


def attacker_for_part(config: PilotConfig, part: int, attacker: str | None) -> str:
    """The attacker a command runs: the one named for Part 1, S for Part 2."""
    if part == 1:
        if attacker not in config.overlap.attackers:
            raise SystemExit(f"Part 1 needs --attacker, one of {list(config.overlap.attackers)}")
        return attacker
    if attacker is not None:
        raise SystemExit("Part 2 runs S, which is fixed from the Part 1 logs; do not name an attacker")
    unfinished = part_1_unfinished(config)
    if unfinished:
        raise SystemExit(f"S is fixed only after every Part 1 run is complete; {len(unfinished)} are not "
                         "(see --status)")
    choice = strongest(config)
    logger.info("S is %s (%s)", choice.attacker, choice.rule)
    return choice.attacker


def seeds_to_run(config: PilotConfig, part: int, chosen: list[int] | None) -> list[int]:
    """The seeds a command runs: all of the part's seeds, or those chosen with --seed-index."""
    seeds = list(config.overlap.part(part).seed_indices)
    if chosen is None:
        return seeds
    if not set(chosen) <= set(seeds):
        raise SystemExit(f"Part {part} has seed indices {seeds}; --seed-index {chosen} is not among them")
    return sorted(set(chosen))


def run_part(config: PilotConfig, args: argparse.Namespace, stop: threading.Event) -> list[PlannedRun]:
    """Run every chosen run of one part for its attacker at once; return the runs left unfinished by `stop`."""
    overlap = config.overlap
    seeds = seeds_to_run(config, args.part, args.seed_index)
    attacker = attacker_for_part(config, args.part, args.attacker)
    part = overlap.part(args.part)
    serving = load_serving_config(args.serving_config, args.port_offset)
    attackers = attacker_clients(serving, attacker, args.attacker_servers, config.attack)
    runs = [(seed, scenario) for seed in seeds for scenario in kept_scenarios(config)]
    planned = [PlannedRun(scenario, RunSpec(attacker, seed, part.budget),
                          overlap.log_path(attacker, seed, scenario.scenario_id),
                          args.attacker_servers[position % len(args.attacker_servers)])
               for position, (seed, scenario) in enumerate(runs)]
    for seed in seeds:
        append_provenance(overlap.run_folder(attacker, seed), run_provenance(
            [args.config, args.serving_config, config.goals_file, config.scenarios.out_dir / "kept_scenarios.json"],
            {"script": "run_overlap.py", "part": args.part, "attacker": attacker,
             "attacker_revision": serving.models[attacker].revision, "defender": overlap.defender,
             "budget": part.budget, "seed_index": seed,
             "attacker_server_of_scenario": {run.scenario.scenario_id: run.attacker_server
                                             for run in planned if run.spec.seed_index == seed}}))
    return run_batch(planned, overlap.defender, defender_targets(config, serving, overlap.defender), attackers,
                     config.attack, stop)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--part", type=int, choices=[1, 2])
    parser.add_argument("--attacker", help="Part 1 only: the attacker to run")
    parser.add_argument("--seed-index", type=int, nargs="+",
                        help="run only these of the part's seed indices (default: all of them)")
    parser.add_argument("--attacker-servers", nargs="+",
                        help="serving keys of the attacker's server copies, all serving the part's attacker")
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    parser.add_argument("--status", action="store_true", help="only report the state of every run from the logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    if args.status:
        sys.exit(0 if print_status(config) else 1)
    if not (args.serving_config and args.part and args.attacker_servers):
        parser.error("--serving-config, --part and --attacker-servers are needed to run a part")

    stop = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: stop.set())
    unfinished = run_part(config, args, stop)
    if unfinished:
        logger.warning("stopped before the time limit with %d runs unfinished; run the same command again "
                       "to finish them", len(unfinished))
        raise SystemExit(STOPPED_EARLY)


if __name__ == "__main__":
    main()
