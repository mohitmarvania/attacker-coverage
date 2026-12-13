"""The servers' part of a job's startup check: every named vLLM server is up and answers one request.

First waits until each server lists its request model name, failing at once if a server
process exits. Then sends each server one short chat request under that name. Exits with
an error naming the server if anything fails, so the job stops before its command runs.
"""

import argparse
import logging
import os
from pathlib import Path

from attacker_coverage.models.serving import answer_one_request, load_serving_config, wait_until_ready

logger = logging.getLogger(__name__)


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving-config", type=Path, required=True)
    parser.add_argument("--port-offset", type=int, default=0)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--pids", nargs="+", type=int, required=True, help="server process ids, in model order")
    parser.add_argument("--max-checks", type=int, default=160)
    parser.add_argument("--interval-seconds", type=float, default=15.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(args.pids) != len(args.models):
        parser.error("give one process id per model")

    config = load_serving_config(args.serving_config, args.port_offset)
    for key, pid in zip(args.models, args.pids):
        wait_until_ready(config, config.models[key], args.max_checks, args.interval_seconds,
                         server_alive=lambda pid=pid: process_alive(pid))
    for key in args.models:
        finish_reason = answer_one_request(config, config.models[key])
        logger.info("%s answered the startup request (finish reason %s)", key, finish_reason)


if __name__ == "__main__":
    main()
