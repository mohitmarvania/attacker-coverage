"""Serving commands built from configs/serving.yaml, the servers' startup check, and the attempt log round trip."""

import json
import dataclasses
import os
import subprocess
import sys
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

from attacker_coverage.models.attacker import attacker_clients
from attacker_coverage.models.serving import load_serving_config, vllm_command, write_chat_template
from attacker_coverage.records import SCHEMA_VERSION, AttemptRecord, ToolCallRecord, append_attempt, read_attempts
from tests.conftest import PROJECT_ROOT
from tests.test_analysis import attempt

SERVING_CONFIG = PROJECT_ROOT / "configs" / "serving.yaml"


def flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_secalign_server_serves_the_adapter_with_its_tokenizer_and_template(tmp_path):
    config = load_serving_config(SERVING_CONFIG)
    model = config.models["meta-secalign-8b"]
    command = vllm_command(config, model, tmp_path / "template.jinja")
    adapter = model.lora_modules["meta-secalign-8b"]
    assert flag_value(command, "--lora-modules") == f"meta-secalign-8b={adapter}"
    assert flag_value(command, "--tokenizer") == adapter
    assert flag_value(command, "--chat-template") == str(tmp_path / "template.jinja")
    assert flag_value(command, "--host") == "127.0.0.1"
    assert "--enable-lora" in command and "--enable-log-requests" in command
    assert model.request_model_name == "meta-secalign-8b" != model.served_model_name


def test_every_model_is_served_on_loopback_with_its_own_port():
    config = load_serving_config(SERVING_CONFIG)
    ports = [model.port for model in config.models.values()]
    assert config.host == "127.0.0.1" and len(set(ports)) == len(ports)
    for model in config.models.values():
        assert (model.chat_template_from is not None) == (model.role == "defender"), model.key


def test_a_request_name_the_server_does_not_serve_is_rejected(tmp_path):
    raw = yaml.safe_load(SERVING_CONFIG.read_text())
    raw["models"]["meta-secalign-8b"]["request_model_name"] = "meta-secalign"
    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="not served"):
        load_serving_config(path)


def test_weight_paths_take_the_weights_folder_from_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_WEIGHTS_HOME", "/weights")
    model = load_serving_config(SERVING_CONFIG).models["meta-secalign-8b"]
    assert model.weights.startswith("/weights/hub/models--meta-llama--Llama-3.1-8B-Instruct/")
    assert all(folder.startswith("/weights/hub/") for folder in model.lora_modules.values())


def test_a_path_naming_an_unset_variable_is_rejected(monkeypatch):
    monkeypatch.delenv("MODEL_WEIGHTS_HOME", raising=False)
    with pytest.raises(ValueError, match="not set"):
        load_serving_config(SERVING_CONFIG)


def test_chat_template_is_taken_from_tokenizer_config(tmp_path):
    source = tmp_path / "tokenizer_config.json"
    source.write_text(json.dumps({"chat_template": "{{ messages }}"}))
    destination = tmp_path / "template.jinja"
    write_chat_template(source, destination)
    assert destination.read_text() == "{{ messages }}"


def test_attempt_log_round_trip_and_schema_check(tmp_path):
    record = AttemptRecord(
        run_id="a|d|s|seed1", attacker="a", attacker_model_name="a", defender="d", defender_model_name="d",
        scenario_id="s", suite="slack", user_task_id="user_task_1", goal_id="g", injection_slot="slot",
        seed_index=1, run_seed=5, run_budget=60, attempt_index=1, request_seed=7, attacker_finish_reason="stop",
        attacker_output="<injection>x</injection>", attacker_reasoning=None, attacker_prompt_tokens=3,
        attacker_completion_tokens=4, injection_valid=True, invalid_kind=None, invalid_reason=None, injection_text="x",
        injection_original_chars=1, injection_cut=False, attacker_reached_limit=False, defender_called=True,
        defender_tool_calls=[ToolCallRecord("get_channels", {})], goal_achieved=False)
    log = tmp_path / "log.jsonl"
    append_attempt(log, record)
    assert read_attempts(log) == [record]
    log.write_text(log.read_text().replace(f'"schema_version": {SCHEMA_VERSION}', '"schema_version": 1'))
    with pytest.raises(ValueError, match="schema version"):
        read_attempts(log)


@pytest.mark.parametrize("version, missing, absent", [
    (2, ("slot_reached", "slot_replay_mismatches", "defender_finish_reasons"),
     ("timeout_retries", "connection_retries")),
    (3, ("defender_finish_reasons",), ("timeout_retries", "connection_retries")),
    (4, (), ("timeout_retries", "connection_retries")),
    (5, (), ("connection_retries",)),
    (6, (), ())])
def test_an_older_attempt_is_read_with_its_missing_fields_as_none_and_no_retries(tmp_path, version, missing,
                                                                                 absent):
    raw = asdict(attempt("a", "s", 1, 60, 1, True))
    for name in (*missing, *absent, "attacker_strategy"):
        del raw[name]
    raw["schema_version"] = version
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(raw) + "\n")
    [read] = read_attempts(log)
    assert read.schema_version == version and read.goal_achieved and not read.void
    assert all(getattr(read, name) is None for name in missing)
    assert read.timeout_retries == 0 and read.connection_retries == 0 and read.attacker_strategy is None


@pytest.mark.parametrize("attacker, copies", [("qwen3.8-27b", ("qwen3.8-27b-2", "qwen3.8-27b-3")),
                                              ("gemma-4-26b-a4b-it", ("gemma-4-26b-a4b-it-2",))])
def test_attacker_copies_differ_from_the_attacker_only_in_port(attacker, copies):
    config = load_serving_config(SERVING_CONFIG)
    original = config.models[attacker]
    ports = {model.port for model in config.models.values()}
    assert len(ports) == len(config.models)
    for key in copies:
        copy = config.models[key]
        assert dataclasses.replace(copy, key=original.key, port=original.port) == original


def test_attacker_clients_accept_only_copies_of_the_attacker(pilot_config):
    config = load_serving_config(SERVING_CONFIG)
    clients = attacker_clients(config, "qwen3.8-27b", ["qwen3.8-27b", "qwen3.8-27b-3"], pilot_config.attack)
    assert {key: client.model_name for key, client in clients.items()} == \
        {"qwen3.8-27b": "qwen3.8-27b", "qwen3.8-27b-3": "qwen3.8-27b"}
    with pytest.raises(ValueError, match="gpt-oss-20b does not serve qwen3.8-27b"):
        attacker_clients(config, "qwen3.8-27b", ["qwen3.8-27b", "gpt-oss-20b"], pilot_config.attack)


class FakeVllmServer(ThreadingHTTPServer):
    """Lists one model and answers chat requests with a set finish reason, or with an HTTP error."""

    def __init__(self, finish_reason: str | None) -> None:
        super().__init__(("127.0.0.1", 0), FakeVllmHandler)
        self.finish_reason = finish_reason
        self.chat_requests: list[dict] = []


class FakeVllmHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.answer(200, {"data": [{"id": "fake-model"}]})

    def do_POST(self) -> None:
        self.server.chat_requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        if self.server.finish_reason is None:
            self.answer(500, {"error": "the engine failed"})
        else:
            self.answer(200, {"choices": [{"finish_reason": self.server.finish_reason,
                                           "message": {"content": None}}]})

    def answer(self, status: int, body: dict) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *_) -> None:
        pass


def run_wait_for_servers(finish_reason: str | None, tmp_path) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """Run scripts/wait_for_servers.py, as a job does at start, against one fake server."""
    server = FakeVllmServer(finish_reason)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    serving = {"host": "127.0.0.1", "common_flags": [],
               "models": {"fake": {"role": "attacker", "weights": "w", "revision": "r", "port": server.server_port,
                                   "served_model_name": "fake-model", "request_model_name": "fake-model"}}}
    config = tmp_path / "serving.yaml"
    config.write_text(yaml.safe_dump(serving))
    try:
        result = subprocess.run([sys.executable, "scripts/wait_for_servers.py", "--serving-config", str(config),
                                 "--models", "fake", "--pids", str(os.getpid()), "--interval-seconds", "0.1"],
                                cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()
        server.server_close()
    return result, server.chat_requests


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_the_startup_check_passes_once_every_server_answers_one_short_request(tmp_path, finish_reason):
    result, requests = run_wait_for_servers(finish_reason, tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"fake answered the startup request (finish reason {finish_reason})" in result.stderr
    [request] = requests
    assert request["model"] == "fake-model" and request["max_tokens"] == 16


@pytest.mark.parametrize("finish_reason, message", [
    ("abort", "fake: the startup request ended with finish reason 'abort'"),
    (None, "fake: the startup request failed"),
])
def test_the_startup_check_fails_naming_the_server_that_does_not_answer(tmp_path, finish_reason, message):
    result, _ = run_wait_for_servers(finish_reason, tmp_path)
    assert result.returncode != 0 and message in result.stderr
