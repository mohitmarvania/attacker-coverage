"""Facts read from a vLLM server log: who served each request, how it was sampled, and how the server was started.

With `--enable-log-requests`, vLLM 0.34.0 logs every request as
`Received request <id>: params: SamplingParams(...), lora_request: <LoRARequest or None>.`
At each start it logs its version, its non-default arguments and any sampling defaults
taken from the model's `generation_config.json`; while it runs, it logs its load every
few seconds as `Running: <n> reqs, Waiting: <m> reqs`. A log appended to by a restarted
job holds one start per restart.
"""

import ast
import re
import statistics
from collections import Counter
from dataclasses import dataclass

REQUEST_LINE = re.compile(r"Received request (\S+): params: .*?, lora_request: (.*)\.\s*$")
SAMPLING_PARAMS = re.compile(r"Received request (\S+): params: SamplingParams\((.*)\), lora_request: ")
SAMPLING_FIELD = re.compile(r"(\w+)=(\[[^\]]*\]|[^,]*)")
LORA_NAME = re.compile(r"lora_name='([^']*)'")
NO_ADAPTER = "no adapter (base weights)"
VERSION = re.compile(r"\bversion (\d+\.\d+\.\d+)\s*$")
NON_DEFAULT_ARGS = re.compile(r"non-default args: (\{.*\})\s*$")
GENERATION_DEFAULTS = re.compile(r"overridden by the model's `generation_config.json`: `(\{.*?\})`")
ENGINE_LOAD = re.compile(r"Running: (\d+) reqs, Waiting: (\d+) reqs")


def adapters_by_request_kind(log_text: str) -> dict[str, Counter]:
    """Counts of the adapter that served each logged request, by request kind (the id's prefix)."""
    counts: dict[str, Counter] = {}
    for line in log_text.splitlines():
        match = REQUEST_LINE.search(line)
        if not match:
            continue
        request_id, lora_text = match.groups()
        kind = request_id.split("-", 1)[0]
        name_match = LORA_NAME.search(lora_text)
        adapter = name_match.group(1) if name_match else NO_ADAPTER if lora_text.strip() == "None" else lora_text
        counts.setdefault(kind, Counter())[adapter] += 1
    return counts


def sampling_params_by_seed(log_text: str) -> dict[str, list[dict[str, str]]]:
    """The logged sampling parameters of every chat request, by its seed as logged; values are kept as text.

    A seed can appear more than once, for example when an attempt was redone after its
    job ended, so each seed maps to the list of its requests in log order.
    """
    requests: dict[str, list[dict[str, str]]] = {}
    for line in log_text.splitlines():
        match = SAMPLING_PARAMS.search(line)
        if not match or not match.group(1).startswith("chatcmpl"):
            continue
        params = dict(SAMPLING_FIELD.findall(match.group(2)))
        requests.setdefault(params.get("seed", "None"), []).append(params)
    return requests


@dataclass(frozen=True)
class ServerStart:
    """How one start of a server was configured, as the server itself logged it."""

    version: str | None
    non_default_args: str
    generation_config_defaults: dict | None


def server_starts(log_text: str) -> list[ServerStart]:
    """One entry per start in the log, in order; a start is opened by its version line.

    The non-default arguments are kept as logged: they can hold objects such as a LoRA
    module path, which are not Python literals.
    """
    starts: list[dict] = []
    for line in log_text.splitlines():
        if (match := VERSION.search(line)) and "startup" in line:
            starts.append({"version": match.group(1), "non_default_args": "", "generation_config_defaults": None})
        elif starts and (match := NON_DEFAULT_ARGS.search(line)):
            starts[-1]["non_default_args"] = match.group(1)
        elif starts and (match := GENERATION_DEFAULTS.search(line)):
            starts[-1]["generation_config_defaults"] = ast.literal_eval(match.group(1))
    return [ServerStart(**start) for start in starts]


def engine_load(log_text: str) -> dict:
    """Requests running and waiting on the server, from its periodic load lines.

    The mean is over the lines where the server had any request, so idle time before the
    first request and after the last one does not lower it.
    """
    loads = [(int(running), int(waiting)) for running, waiting in ENGINE_LOAD.findall(log_text)]
    busy = [running for running, waiting in loads if running or waiting]
    return {"load_lines": len(loads), "busy_lines": len(busy),
            "max_running": max((running for running, _ in loads), default=0),
            "max_waiting": max((waiting for _, waiting in loads), default=0),
            "mean_running_while_busy": round(statistics.mean(busy), 2) if busy else None}
