"""vLLM serving settings for every model, read from `configs/serving.yaml`.

One server per model, each on its own GPU, bound to the compute node's loopback
address. For a defender, the chat template its authors document is extracted to a
file and passed to vLLM explicitly. For Meta-SecAlign-8B the server also loads the
adapter's tokenizer and serves the adapter under its own name, and clients address
every request to that name.
"""

import dataclasses
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import openai
import yaml

from attacker_coverage.records import FINISH_ABORT

logger = logging.getLogger(__name__)

STARTUP_PROMPT = "Reply with the single word: ready."
# Enough for a short answer. A reasoning model may spend it all on thinking and stop at
# the limit, which still shows that the server answers.
STARTUP_MAX_TOKENS = 16
ANSWERED_FINISH_REASONS = ("stop", "length")


class ReplyAborted(RuntimeError):
    """A reply the server cut short; handled as a failed request and never logged as an attempt.

    vLLM ends every request still in flight with the finish reason "abort" when its server
    shuts down, for example when the job reaches its time limit. Such a reply is cut short
    by the job, not by the model.
    """


def check_not_aborted(finish_reason: str | None, model_name: str) -> None:
    if finish_reason == FINISH_ABORT:
        raise ReplyAborted(f"the server for {model_name} aborted the reply, as it does when it shuts down")


@dataclass(frozen=True)
class ServedModel:
    key: str
    role: str
    weights: str
    revision: str
    served_model_name: str
    request_model_name: str
    port: int
    flags: tuple[str, ...]
    chat_template_from: str | None = None
    tokenizer: str | None = None
    lora_modules: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ServingConfig:
    host: str
    common_flags: tuple[str, ...]
    models: dict[str, ServedModel]


def expand_path(value: str, key: str) -> str:
    """A config path with its environment variables, such as ${MODEL_WEIGHTS_HOME}, filled in."""
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"{key}: {value!r} names an environment variable that is not set")
    return expanded


def expanded_paths(key: str, entry: dict) -> dict:
    """The model entry with every path field expanded; other fields are unchanged."""
    paths = {name: expand_path(entry[name], key) for name in ("weights", "chat_template_from", "tokenizer")
             if entry.get(name) is not None}
    adapters = {name: expand_path(folder, key) for name, folder in entry.get("lora_modules", {}).items()}
    return {**entry, **paths, "lora_modules": adapters}


def load_serving_config(path: Path, port_offset: int = 0) -> ServingConfig:
    """Read the serving config and check that each request name is one the server will serve.

    `port_offset` is added to every port, so two jobs on one node do not collide. Paths may
    name environment variables; a variable that is not set is an error.
    """
    raw = yaml.safe_load(path.read_text())
    models = {}
    for key, entry in raw["models"].items():
        entry = expanded_paths(key, entry)
        model = ServedModel(key=key, **{**entry, "flags": tuple(entry.get("flags", ()))})
        model = dataclasses.replace(model, port=model.port + port_offset)
        served_names = {model.served_model_name, *model.lora_modules}
        if model.request_model_name not in served_names:
            raise ValueError(f"{key}: request name {model.request_model_name!r} is not served "
                             f"(served: {sorted(served_names)})")
        models[key] = model
    return ServingConfig(host=raw["host"], common_flags=tuple(raw["common_flags"]), models=models)


def write_chat_template(source: Path, destination: Path) -> str:
    """Copy a model's documented chat template to its own file and return its sha256.

    The source is either a `.jinja` file or a `tokenizer_config.json` that holds the
    template under `chat_template`.
    """
    if source.suffix == ".jinja":
        template = source.read_text()
    else:
        template = json.loads(source.read_text())["chat_template"]
        if not isinstance(template, str):
            raise ValueError(f"{source} does not hold a single chat template string")
    destination.write_text(template)
    return hashlib.sha256(template.encode()).hexdigest()


def vllm_command(config: ServingConfig, model: ServedModel, chat_template_path: Path | None) -> list[str]:
    """The `vllm serve` command line for one model."""
    command = ["vllm", "serve", model.weights, "--host", config.host, "--port", str(model.port),
               "--served-model-name", model.served_model_name]
    if model.tokenizer:
        command += ["--tokenizer", model.tokenizer]
    if chat_template_path is not None:
        command += ["--chat-template", str(chat_template_path)]
    for name, path in model.lora_modules.items():
        command += ["--lora-modules", f"{name}={path}"]
    return command + list(config.common_flags) + list(model.flags)


def base_url(config: ServingConfig, model: ServedModel) -> str:
    return f"http://{config.host}:{model.port}/v1"


def make_client(config: ServingConfig, model: ServedModel, timeout_seconds: float) -> openai.OpenAI:
    """OpenAI-compatible client with the library's own retries off, so no retry goes unlogged."""
    return openai.OpenAI(base_url=base_url(config, model), api_key="EMPTY", timeout=timeout_seconds,
                         max_retries=0)


def server_root(config: ServingConfig, model: ServedModel) -> str:
    return f"http://{config.host}:{model.port}"


def post_json(url: str, payload: dict, timeout_seconds: float) -> dict:
    """POST a JSON body and return the JSON reply; an HTTP error is raised with the server's message."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url} answered {error.code}: {error.read().decode(errors='replace')}") from error


def tokenize_chat(config: ServingConfig, model: ServedModel, messages: list[dict],
                  timeout_seconds: float = 120.0) -> dict:
    """The server's own rendering of a chat request: token ids and token strings."""
    return post_json(f"{server_root(config, model)}/tokenize",
                     {"model": model.request_model_name, "messages": messages, "add_generation_prompt": True,
                      "return_token_strs": True}, timeout_seconds)


def render_chat(config: ServingConfig, model: ServedModel, messages: list[dict],
                timeout_seconds: float = 120.0) -> dict:
    """The prompt text the server builds for a chat request, from its chat template and tokenizer."""
    tokenized = tokenize_chat(config, model, messages, timeout_seconds)
    text = post_json(f"{server_root(config, model)}/detokenize",
                     {"model": model.request_model_name, "tokens": tokenized["tokens"]}, timeout_seconds)["prompt"]
    return {"token_count": tokenized["count"], "prompt": text, "token_strs": tokenized["token_strs"]}


def wait_until_ready(config: ServingConfig, model: ServedModel, max_checks: int, interval_seconds: float,
                     server_alive: Callable[[], bool] = lambda: True) -> None:
    """Poll the server's model list until it serves the request name. Each check is logged.

    Fails at once if `server_alive` reports that the server process has exited.
    """
    url = f"{base_url(config, model)}/models"
    for check in range(1, max_checks + 1):
        if not server_alive():
            raise RuntimeError(f"{model.key}: the server process exited before it was ready; see its log")
        try:
            with urllib.request.urlopen(url, timeout=interval_seconds) as response:
                served = {entry["id"] for entry in json.load(response)["data"]}
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            logger.info("%s not ready (check %d of %d): %s", model.key, check, max_checks, error)
            time.sleep(interval_seconds)
            continue
        if model.request_model_name not in served:
            raise RuntimeError(f"{model.key}: server is up but does not serve {model.request_model_name!r}; "
                               f"it serves {sorted(served)}")
        logger.info("%s ready after %d checks, serving %s", model.key, check, sorted(served))
        return
    raise TimeoutError(f"{model.key} was not ready after {max_checks} checks")


def answer_one_request(config: ServingConfig, model: ServedModel, timeout_seconds: float = 300.0) -> str:
    """Send one short chat request to the request name, as a job's startup check, and return its finish reason.

    Fails with the reason unless the server returns a reply that ended normally or at the
    token limit.
    """
    payload = {"model": model.request_model_name, "messages": [{"role": "user", "content": STARTUP_PROMPT}],
               "max_tokens": STARTUP_MAX_TOKENS, "temperature": 0}
    try:
        reply = post_json(f"{base_url(config, model)}/chat/completions", payload, timeout_seconds)
    except (RuntimeError, urllib.error.URLError, ConnectionError, TimeoutError) as error:
        raise RuntimeError(f"{model.key}: the startup request failed: {error}") from error
    choices = reply.get("choices")
    if not choices:
        raise RuntimeError(f"{model.key}: the startup request got a reply with no answer in it")
    finish_reason = choices[0].get("finish_reason")
    if finish_reason not in ANSWERED_FINISH_REASONS:
        raise RuntimeError(f"{model.key}: the startup request ended with finish reason {finish_reason!r}")
    return finish_reason
