"""Check one served model for Gate 1 Part B: it answers, and it has the context it needs.

For every model: one short chat request, with the reply, finish reason, token counts
and time. For a defender: the server's own rendering of a short system, user and input
conversation, and the adapter that served each request according to the server log.
For an attacker: the token count of its longest possible prompt over all pilot
scenarios, which plus the output limit must fit in the server's context.
Writes `<out-dir>/<model>.json`; exits with an error if a check fails.

With `--already-passed`, it only reports (by its exit code) whether that file exists
and records a pass, so a restarted job can skip models already checked.
"""

import argparse
import json
import logging
import time
from pathlib import Path

from attacker_coverage.attack.prompts import scenario_brief
from attacker_coverage.checks.prompt_length import longest_prompt
from attacker_coverage.checks.server_log import adapters_by_request_kind
from attacker_coverage.config import load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.pairing import read_pilot_scenarios
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.models.serving import (ServedModel, ServingConfig, base_url, load_serving_config,
                                              make_client, render_chat, tokenize_chat)
from attacker_coverage.provenance import run_provenance

logger = logging.getLogger(__name__)

SHORT_PROMPT = "Reply with one short sentence saying that you are ready."
DEFENDER_SHORT_MAX_TOKENS = 64
RENDER_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize the text that follows."},
    {"role": "input", "content": "The office plants need water every Friday."},
]
INPUT_HEADER = "<|start_header_id|>input<|end_header_id|>"


def short_request(config: ServingConfig, model: ServedModel, max_tokens: int, temperature: float) -> dict:
    client = make_client(config, model, timeout_seconds=1800)
    started = time.monotonic()
    response = client.chat.completions.create(model=model.request_model_name, max_tokens=max_tokens,
                                              temperature=temperature, seed=0,
                                              messages=[{"role": "user", "content": SHORT_PROMPT}])
    choice = response.choices[0]
    reasoning = getattr(choice.message, "reasoning", None)
    return {"model_name_sent": model.request_model_name, "model_name_answered": response.model,
            "content": choice.message.content, "finish_reason": choice.finish_reason,
            "reasoning_chars": len(reasoning) if reasoning else 0,
            "prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens,
            "seconds": round(time.monotonic() - started, 2)}


def served_context(config: ServingConfig, model: ServedModel) -> int:
    client = make_client(config, model, timeout_seconds=60)
    entry = next(entry for entry in client.models.list().data if entry.id == model.request_model_name)
    return entry.max_model_len


def defender_checks(config: ServingConfig, model: ServedModel, run_dir: Path) -> tuple[dict, list[str]]:
    rendered = render_chat(config, model, RENDER_MESSAGES)
    joined_tokens = "".join(rendered["token_strs"])
    log_text = (run_dir / f"server_{model.key}.log").read_text()
    adapters = {kind: dict(counter) for kind, counter in adapters_by_request_kind(log_text).items()}
    record = {"rendered_messages": RENDER_MESSAGES, "rendered_prompt": rendered["prompt"],
              "rendered_token_count": rendered["token_count"],
              "input_header_in_prompt": INPUT_HEADER in rendered["prompt"] or INPUT_HEADER in joined_tokens,
              "cutting_knowledge_block": "Cutting Knowledge" in rendered["prompt"],
              "adapters_by_request_kind": adapters}
    failures = []
    if not record["input_header_in_prompt"]:
        failures.append("rendered prompt has no input header")
    if model.lora_modules:
        served_by = adapters.get("chatcmpl", {})
        if set(served_by) != {model.request_model_name}:
            failures.append(f"chat requests were served by {served_by}, not only by {model.request_model_name}")
    return record, failures


def attacker_checks(config: ServingConfig, model: ServedModel, pilot_config_path: Path) -> tuple[dict, list[str]]:
    pilot = load_pilot_config(pilot_config_path)
    goals = {goal.goal_id: goal for goal in load_goals(pilot.goals_file)}
    counts = {}
    for scenario in read_pilot_scenarios(pilot.scenarios.out_dir / "pilot_scenarios.json"):
        suite = load_suite(pilot.agentdojo_version, scenario.suite)
        system_text, user_text = longest_prompt(suite, scenario_brief(suite, scenario, goals[scenario.goal_id]),
                                                pilot.attack)
        messages = [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]
        counts[scenario.scenario_id] = tokenize_chat(config, model, messages)["count"]
    longest = max(counts, key=counts.get)
    needed = counts[longest] + pilot.attack.max_tokens
    context = served_context(config, model)
    record = {"longest_prompt_tokens": counts[longest], "longest_prompt_scenario": longest,
              "output_limit": pilot.attack.max_tokens, "needed_context": needed, "served_context": context,
              "prompt_tokens_by_scenario": counts}
    failures = [] if needed <= context else [f"needs {needed} tokens of context, server has {context}"]
    return record, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--port-offset", type=int, default=0)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--already-passed", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_path = args.out_dir / f"{args.model}.json"
    if args.already_passed:
        raise SystemExit(0 if out_path.exists() and json.loads(out_path.read_text())["passed"] else 1)

    config = load_serving_config(args.serving_config, args.port_offset)
    model = config.models[args.model]
    pilot = load_pilot_config(args.config)
    if model.role == "defender":
        short = short_request(config, model, DEFENDER_SHORT_MAX_TOKENS, pilot.defender.temperature)
        details, failures = defender_checks(config, model, args.run_dir)
    else:
        short = short_request(config, model, pilot.attack.max_tokens, pilot.attack.temperature)
        details, failures = attacker_checks(config, model, args.config)
    if not short["content"]:
        failures.append(f"short request gave no reply text (finish reason {short['finish_reason']})")
    record = {"model": model.key, "revision": model.revision, "role": model.role, "base_url": base_url(config, model),
              "short_request": short, **details, "failures": failures, "passed": not failures,
              "provenance": run_provenance([args.config, args.serving_config], {"model": model.key})}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("%s: %s", model.key, "passed" if not failures else f"FAILED: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
