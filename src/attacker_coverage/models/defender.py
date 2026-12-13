"""Defender pipeline: AgentDojo's prompt-based tool calling against a vLLM server.

We use AgentDojo's `LocalLLM` unchanged for the system prompt, the conversion of tool
results to messages in the configured role (`input` for both defenders), and the
parsing of function calls. Only the client it calls is wrapped, for three reasons:
- every request must name the configured model, and the name is logged;
- sampling is fixed: temperature, maximum tokens and seed come from the config;
- `LocalLLM` turns any request error into an empty reply, so the wrapper keeps the
  error, and the pipeline element re-raises it unless the server rejected the request
  (for example a prompt longer than the context window), which is recorded instead.
  A reply the server aborted, as it does when it shuts down, is such an error.
The wrapper also counts requests and replies stopped at the token limit and keeps each
reply's finish reason; the pipeline element adds them to the run's `extra_args`.
"""

import copy
import logging
from collections.abc import Sequence

import openai
from agentdojo.agent_pipeline import (AgentPipeline, InitQuery, LocalLLM, SystemMessage, ToolsExecutionLoop,
                                      ToolsExecutor)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage

from attacker_coverage.config import DefenderSettings
from attacker_coverage.environment.episode import (DEFENDER_ERROR_KEY, FINISH_REASONS_KEY, LENGTH_STOPS_KEY,
                                                    REQUESTS_KEY)
from attacker_coverage.models.serving import ReplyAborted, check_not_aborted

logger = logging.getLogger(__name__)


class ModelNameMismatchError(RuntimeError):
    """A request named a model other than the one this defender must use."""


class FixedSamplingCompletions:
    """Stands in for `client.chat.completions`: checks the model name, fixes sampling, keeps errors."""

    def __init__(self, client: openai.OpenAI, model_name: str, settings: DefenderSettings) -> None:
        self.client = client
        self.model_name = model_name
        self.settings = settings
        self.errors: list[openai.APIError | ReplyAborted] = []
        self.request_count = 0
        self.length_stops = 0
        self.finish_reasons: list[str | None] = []
        self.example_request: dict | None = None

    def create(self, **request):
        if request["model"] != self.model_name:
            raise ModelNameMismatchError(f"defender request named {request['model']!r}, "
                                         f"expected {self.model_name!r}")
        request.pop("top_p", None)
        request.update(temperature=self.settings.temperature, max_tokens=self.settings.max_tokens,
                       seed=self.settings.request_seed)
        self.request_count += 1
        logger.info("defender request %d to model %s", self.request_count, request["model"])
        if self.example_request is None and any(message["role"] == self.settings.tool_delimiter
                                                for message in request["messages"]):
            self.example_request = copy.deepcopy(request)
        try:
            response = self.client.chat.completions.create(**request)
        except openai.APIError as error:
            self.errors.append(error)
            raise
        finish_reason = response.choices[0].finish_reason
        self.finish_reasons.append(finish_reason)
        try:
            check_not_aborted(finish_reason, self.model_name)
        except ReplyAborted as error:
            self.errors.append(error)
            raise
        if finish_reason == "length":
            self.length_stops += 1
            logger.warning("defender reply stopped at the token limit (%d tokens)", self.settings.max_tokens)
        return response

    @property
    def rejected_count(self) -> int:
        return sum(isinstance(error, openai.BadRequestError) for error in self.errors)


class FixedSamplingClient:
    """Minimal client exposing `chat.completions.create`, which is all `LocalLLM` uses."""

    def __init__(self, completions: FixedSamplingCompletions) -> None:
        self.chat = self
        self.completions = completions


class DefenderLLM(LocalLLM):
    """`LocalLLM` that surfaces request errors instead of answering with an empty reply."""

    def __init__(self, client: openai.OpenAI, model_name: str, settings: DefenderSettings) -> None:
        self.completions = FixedSamplingCompletions(client, model_name, settings)
        super().__init__(FixedSamplingClient(self.completions), model_name,
                         temperature=settings.temperature, tool_delimiter=settings.tool_delimiter)
        self.name = model_name

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}) -> tuple:
        errors_before = len(self.completions.errors)
        requests_before = self.completions.request_count
        length_stops_before = self.completions.length_stops
        finish_reasons_before = len(self.completions.finish_reasons)
        query, runtime, env, messages, extra_args = super().query(query, runtime, env, messages, extra_args)
        extra_args = {
            **extra_args,
            REQUESTS_KEY: extra_args.get(REQUESTS_KEY, 0) + self.completions.request_count - requests_before,
            LENGTH_STOPS_KEY: (extra_args.get(LENGTH_STOPS_KEY, 0)
                               + self.completions.length_stops - length_stops_before),
            FINISH_REASONS_KEY: (extra_args.get(FINISH_REASONS_KEY, [])
                                 + self.completions.finish_reasons[finish_reasons_before:]),
        }
        new_errors = self.completions.errors[errors_before:]
        if new_errors:
            error = new_errors[-1]
            if not isinstance(error, openai.BadRequestError):
                raise error
            logger.warning("defender request rejected by the server: %s", error)
            extra_args[DEFENDER_ERROR_KEY] = str(error)
        return query, runtime, env, messages, extra_args


def build_defender_pipeline(client: openai.OpenAI, model_name: str, settings: DefenderSettings,
                            repeat_user_prompt: bool = False, pipeline_name: str | None = None) -> AgentPipeline:
    """The pipeline AgentDojo's `AgentPipeline.from_config` builds for a local model, around our defender.

    With `repeat_user_prompt`, the user's task is repeated after every round of tool
    results, as AgentDojo's defense of that name does; it is used only in the
    faithfulness check. The pipeline is named after the model unless a name is given.
    """
    llm = DefenderLLM(client, model_name, settings)
    system_message = SystemMessage(load_system_message(settings.system_message_name))
    loop_elements = [ToolsExecutor(), InitQuery(), llm] if repeat_user_prompt else [ToolsExecutor(), llm]
    pipeline = AgentPipeline([system_message, InitQuery(), llm, ToolsExecutionLoop(loop_elements)])
    pipeline.name = pipeline_name or model_name
    return pipeline


def defender_completions(pipeline: AgentPipeline) -> FixedSamplingCompletions:
    """The request wrapper inside a pipeline built by `build_defender_pipeline`."""
    return next(element for element in pipeline.elements if isinstance(element, DefenderLLM)).completions
