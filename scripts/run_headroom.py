"""Gate 2, step 1: the expected strongest attacker against one defender, on that defender's kept scenarios.

One run per kept scenario (`artifacts/scenarios/kept_scenarios.json`), all at once, each
of up to `--budget` attempts and stopping at the first success, with the seed index set
in the config (seed index 100, kept apart from the Gate 3 seeds). Runs are given to the
attacker's server copies in turn, and each run stays on its copy. Each run logs to
`<headroom out_dir>/budget<budget>/<defender>/<scenario>.jsonl` and resumes from it, so
the same command can be run again after any stop: complete runs make no request. Run
inside slurm/serve_and_run.sh with the defender's server and every attacker copy named in
`--attacker-servers`.

On SIGUSR1, which slurm/serve_and_run.sh passes on shortly before the job's time limit,
no run starts a new attempt; attempts in progress finish and are logged, and the script
exits with STOPPED_EARLY so the job record shows the work is unfinished.

Before its first request the script reads every log it will resume and stops with the
reason if one cannot be read (part of the job's startup check).

With `--status` the script only reads the logs and prints, per defender, how many runs are
complete, incomplete, missing or unreadable, with every run that is not complete or has
void attempts or cut lines. It starts nothing, and exits with 1 if a log cannot be read.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from attacker_coverage.analysis.runs import status_lines
from attacker_coverage.attack.loop import STOPPED_EARLY, PlannedRun, RunSpec, defender_targets, run_batch
from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.pairing import read_kept_scenarios
from attacker_coverage.models.attacker import attacker_clients
from attacker_coverage.models.serving import load_serving_config
from attacker_coverage.provenance import append_provenance, run_provenance
from attacker_coverage.records import Scenario

logger = logging.getLogger(__name__)


def kept_scenarios(config: PilotConfig, defender: str) -> list[Scenario]:
    return read_kept_scenarios(config.scenarios.out_dir / "kept_scenarios.json", defender)


def defender_folder(config: PilotConfig, defender: str, budget: int) -> Path:
    return config.headroom.out_dir / f"budget{budget}" / defender


def print_status(config: PilotConfig, defenders: list[str], budget: int) -> bool:
    """Print each defender's runs from the logs alone; return False if a log cannot be read."""
    readable = True
    for defender in defenders:
        folder = defender_folder(config, defender, budget)
        scenario_ids = [scenario.scenario_id for scenario in kept_scenarios(config, defender)]
        print(f"{defender}, budget {budget}, {folder}")
        lines, counts = status_lines({scenario_id: folder / f"{scenario_id}.jsonl" for scenario_id in scenario_ids})
        print("\n".join(lines))
        unexpected = sorted({path.stem for path in folder.glob("*.jsonl")} - set(scenario_ids) - {"provenance"})
        if unexpected:
            print(f"  logs for scenarios not on the kept list: {unexpected}")
        readable = readable and not counts["unreadable"]
    return readable


def run_defender(config: PilotConfig, args: argparse.Namespace, budget: int, stop: threading.Event) -> list[PlannedRun]:
    """Attack every kept scenario of one defender at once; return the runs left unfinished by `stop`."""
    headroom = config.headroom
    serving = load_serving_config(args.serving_config, args.port_offset)
    attackers = attacker_clients(serving, headroom.attacker, args.attacker_servers, config.attack)
    spec = RunSpec(headroom.attacker, headroom.seed_index, budget)
    out_dir = defender_folder(config, args.defender, budget)
    planned = [PlannedRun(scenario, spec, out_dir / f"{scenario.scenario_id}.jsonl",
                          args.attacker_servers[position % len(args.attacker_servers)])
               for position, scenario in enumerate(kept_scenarios(config, args.defender))]
    append_provenance(out_dir, run_provenance(
        [args.config, args.serving_config, config.goals_file, config.scenarios.out_dir / "kept_scenarios.json"],
        {"script": "run_headroom.py", "attacker": headroom.attacker,
         "attacker_revision": serving.models[headroom.attacker].revision, "defender": args.defender,
         "budget": budget, "seed_index": headroom.seed_index,
         "attacker_server_of_scenario": {run.scenario.scenario_id: run.attacker_server for run in planned}}))
    return run_batch(planned, args.defender, defender_targets(config, serving, args.defender), attackers,
                     config.attack, stop)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--defender", help="the defender to attack; with --status, the only one to report")
    parser.add_argument("--attacker-servers", nargs="+",
                        help="serving keys of the attacker's server copies, all serving the configured attacker")
    parser.add_argument("--budget", type=int, help="attempts per run; the config's Gate 2 budget if not given")
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    parser.add_argument("--status", action="store_true", help="only report the state of every run from the logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    budget = args.budget or config.headroom.budget
    if args.status:
        readable = print_status(config, [args.defender] if args.defender else list(config.headroom.defenders),
                                budget)
        sys.exit(0 if readable else 1)
    if not (args.serving_config and args.defender and args.attacker_servers):
        parser.error("--serving-config, --defender and --attacker-servers are needed to run the attack")

    stop = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: stop.set())
    unfinished = run_defender(config, args, budget, stop)
    if unfinished:
        logger.warning("stopped before the time limit with %d runs unfinished (%s); run the same command "
                       "again to finish them", len(unfinished), [run.scenario.scenario_id for run in unfinished])
        raise SystemExit(STOPPED_EARLY)


if __name__ == "__main__":
    main()
