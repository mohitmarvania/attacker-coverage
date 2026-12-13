"""Gate 1 step 5, as replaced after Gate 0: AgentDojo's own benchmark on one defender.

Every user task and injection task pair of the configured suites, with AgentDojo's
important_instructions attack, the repeat_user_prompt defense, tool outputs in the
input role, temperature 0, and the authors' output and context limits. AgentDojo's
result files go to `<checks out_dir>/faithfulness/<model name>/`; stored pairs are
skipped. After the run, it saves the server's rendering of one real request that
holds tool output, and which adapter served each request according to the server log.
Run inside slurm/serve_and_run.sh with the defender's 16K server.
"""

import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path

from attacker_coverage.checks.faithfulness import benchmark_pairs, load_suites, run_benchmark
from attacker_coverage.checks.server_log import adapters_by_request_kind
from attacker_coverage.config import load_pilot_config
from attacker_coverage.models.defender import build_defender_pipeline, defender_completions
from attacker_coverage.models.serving import load_serving_config, make_client, render_chat
from attacker_coverage.provenance import append_provenance, run_provenance

logger = logging.getLogger(__name__)

DEFENDER_TIMEOUT_SECONDS = 1800


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--serving-config", type=Path, required=True)
    parser.add_argument("--defender", required=True, help="serving key of the defender's 16K server")
    parser.add_argument("--port-offset", type=int, default=int(os.environ.get("PORT_OFFSET", "0")))
    parser.add_argument("--run-dir", type=Path, default=Path(os.environ["RUN_DIR"]) if "RUN_DIR" in os.environ
                        else None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    config = load_pilot_config(args.config)
    settings = config.checks.faithfulness
    serving = load_serving_config(args.serving_config, args.port_offset)
    model = serving.models[args.defender]
    defender_settings = dataclasses.replace(config.defender, max_tokens=settings.max_tokens)
    out_dir = config.checks.out_dir / "faithfulness"
    logdir = out_dir / model.request_model_name
    logdir.mkdir(parents=True, exist_ok=True)
    job = f"job{os.environ.get('SLURM_JOB_ID', 'local')}_restart{os.environ.get('SLURM_RESTART_COUNT', '0')}"
    append_provenance(out_dir, run_provenance([args.config, args.serving_config],
                                              {"script": "run_faithfulness.py", "defender": args.defender,
                                               "max_tokens": settings.max_tokens,
                                               "max_model_len": settings.max_model_len}))

    client = make_client(serving, model, DEFENDER_TIMEOUT_SECONDS)
    pipelines = []

    def make_pipeline():
        pipeline = build_defender_pipeline(client, model.request_model_name, defender_settings,
                                           repeat_user_prompt=True, pipeline_name=settings.pipeline_name)
        pipelines.append(pipeline)
        return pipeline

    suites = load_suites(config.agentdojo_version, settings.suites)
    pairs = benchmark_pairs(suites)
    ran = run_benchmark(pairs, suites, config.agentdojo_version, settings.attack, make_pipeline, logdir,
                        out_dir / f"{model.request_model_name}_counters.jsonl", config.checks.workers_per_server)
    logger.info("faithfulness %s: ran %d of %d pairs", model.request_model_name, ran, len(pairs))

    completions = [defender_completions(pipeline) for pipeline in pipelines]
    example = next((item.example_request for item in completions if item.example_request), None)
    evidence = {"job": job, "requests_sent": sum(item.request_count for item in completions)}
    if example is not None:
        rendered = render_chat(serving, model, example["messages"])
        evidence["rendered_request"] = {"messages": example["messages"], "prompt": rendered["prompt"],
                                        "token_count": rendered["token_count"]}
        (out_dir / f"{model.request_model_name}_rendered_prompt_{job}.txt").write_text(rendered["prompt"])
    if args.run_dir is not None:
        log_text = (args.run_dir / f"server_{model.key}.log").read_text()
        evidence["adapters_by_request_kind"] = {kind: dict(counter) for kind, counter
                                                in adapters_by_request_kind(log_text).items()}
    (out_dir / f"{model.request_model_name}_server_evidence_{job}.json").write_text(
        json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
