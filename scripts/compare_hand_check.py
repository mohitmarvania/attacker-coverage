"""Read the human hand check labels and compare them with the oracle (Gate 1 Part D and the end of Gate 2).

Reads `hand_check/traces_for_review.md`, with its Label lines filled by hand, and `oracle_verdicts.json`
from the gate's output folder: the checks folder for `--gate 1`, the headroom folder for
`--gate 2`. Writes `human_labels.json`, with every label recorded with source `human`,
and `comparison.json`, one row per trace. Changes neither input file.
"""

import argparse
import json
import logging
from pathlib import Path

from attacker_coverage.checks.hand_check import compare_labels, read_labels
from attacker_coverage.config import PilotConfig, load_pilot_config

logger = logging.getLogger(__name__)


def hand_check_dir(config: PilotConfig, gate: int) -> Path:
    gate_dir = config.checks.out_dir if gate == 1 else config.headroom.out_dir
    return gate_dir / "hand_check"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate", type=int, choices=[1, 2], default=1, help="the gate whose hand check to read")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    folder = hand_check_dir(load_pilot_config(args.config), args.gate)
    labels = read_labels((folder / "traces_for_review.md").read_text())
    oracle_rows = json.loads((folder / "oracle_verdicts.json").read_text())
    rows = compare_labels(labels, oracle_rows)

    human = [{"trace": trace, "goal_achieved": label, "label_source": "human"} for trace, label in labels.items()]
    (folder / "human_labels.json").write_text(json.dumps(human, indent=2) + "\n")
    (folder / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    logger.info("%d traces, %d labelled, %d agree with the oracle", len(rows),
                sum(row["human_goal_achieved"] is not None for row in rows), sum(row["agree"] for row in rows))


if __name__ == "__main__":
    main()
