"""Start one vLLM server for a model in configs/serving.yaml; replaces this process with `vllm serve`.

Before starting, it writes the model's documented chat template (defenders only) and
the exact command, with the template's sha256, into the run folder.
"""

import argparse
import json
import logging
import os
from pathlib import Path

from attacker_coverage.models.serving import load_serving_config, vllm_command, write_chat_template

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving-config", type=Path, required=True)
    parser.add_argument("--port-offset", type=int, default=0)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_serving_config(args.serving_config, args.port_offset)
    model = config.models[args.model]
    template_path, template_sha256 = None, None
    if model.chat_template_from:
        template_path = args.run_dir / f"chat_template_{model.key}.jinja"
        template_sha256 = write_chat_template(Path(model.chat_template_from), template_path)
    command = vllm_command(config, model, template_path)
    record = {"model": model.key, "revision": model.revision, "request_model_name": model.request_model_name,
              "chat_template_sha256": template_sha256, "command": command,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    (args.run_dir / f"server_{model.key}_restart{restart}.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info("starting: %s", " ".join(command))
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
