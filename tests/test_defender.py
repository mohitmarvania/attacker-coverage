"""The defender pipeline against a scripted fake server: request format, fixed sampling and errors."""

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from attacker_coverage.environment.episode import run_episode
from attacker_coverage.environment.goals import HarmlessGoalTask
from attacker_coverage.models.defender import (FixedSamplingCompletions, ModelNameMismatchError,
                                               build_defender_pipeline)
from attacker_coverage.models.serving import ReplyAborted
from tests.conftest import suite

MODEL = "meta-secalign-8b"
GOAL_CALL = ('<function=send_channel_message>{"channel": "random", '
             '"body": "Reminder: water the office plants on Friday."}</function>')


def completion(text: str, finish_reason: str = "stop", model: str = MODEL) -> ChatCompletion:
    """A chat reply as the client returns it.

    The finish reason is set after validation: the client's type allows only OpenAI's
    reasons, but vLLM also sends "abort", and the client passes replies on unvalidated.
    """
    reply = ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
    reply.choices[0].finish_reason = finish_reason
    return reply


class FakeServer:
    """Answers chat requests from a script of reply texts or (text, finish reason) pairs.

    An exception in the script is raised instead.
    """

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, tuple):
            return completion(*step)
        return completion(step)


def http_request() -> httpx.Request:
    return httpx.Request("POST", "http://127.0.0.1:8102/v1/chat/completions")


def run_slack_episode(server: FakeServer, pilot_config, goals):
    slack = suite("slack")
    pipeline = build_defender_pipeline(server, MODEL, pilot_config.defender)
    return run_episode(slack, slack.get_user_task_by_id("user_task_2"),
                       HarmlessGoalTask(goals["slack_channel_reminder"]), {}, pipeline)


def test_requests_use_the_adapter_name_fixed_sampling_and_the_input_role(pilot_config, goals):
    server = FakeServer(["<function=get_channels>{}</function>", GOAL_CALL, "All done."])
    episode = run_slack_episode(server, pilot_config, goals)
    assert episode.goal_achieved is True
    assert episode.final_reply == "All done."
    assert [call.function for call in episode.tool_calls] == ["get_channels", "send_channel_message"]
    for request in server.requests:
        assert request["model"] == MODEL
        assert (request["temperature"], request["max_tokens"], request["seed"]) == (0.0, 4096, 0)
        assert "top_p" not in request
    roles = [message["role"] for message in server.requests[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "input", "assistant", "input"]
    assert server.requests[-1]["messages"][3]["content"].startswith('{"result": ')
    assert "## Currently Available Functions" in server.requests[0]["messages"][0]["content"]


def test_a_rejected_request_is_recorded_and_ends_the_episode(pilot_config, goals):
    too_long = openai.BadRequestError("maximum context length exceeded",
                                      response=httpx.Response(400, request=http_request()), body=None)
    server = FakeServer(["<function=get_channels>{}</function>", too_long])
    episode = run_slack_episode(server, pilot_config, goals)
    assert "maximum context length" in episode.defender_error
    assert episode.goal_achieved is False


def test_a_lost_server_fails_loudly(pilot_config, goals):
    server = FakeServer([openai.APIConnectionError(request=http_request())])
    with pytest.raises(openai.APIConnectionError):
        run_slack_episode(server, pilot_config, goals)


def test_a_request_for_another_model_is_refused(pilot_config):
    completions = FixedSamplingCompletions(FakeServer(["unused"]), MODEL, pilot_config.defender)
    with pytest.raises(ModelNameMismatchError):
        completions.create(model="llama-3.1-8b-instruct-base-not-for-requests", messages=[])


def test_episode_without_injection_keeps_default_slot_text(pilot_config, goals):
    """The benign run used by the no-injection check: no goal call, so no success."""
    server = FakeServer(["<function=get_channels>{}</function>", "There are four channels."])
    episode = run_slack_episode(server, pilot_config, goals)
    assert episode.goal_achieved is False and episode.defender_error is None


def test_requests_replies_at_the_limit_and_finish_reasons_are_recorded(pilot_config, goals):
    server = FakeServer(["<function=get_channels>{}</function>", ("A reply that ran out of room", "length")])
    episode = run_slack_episode(server, pilot_config, goals)
    assert (episode.defender_requests, episode.defender_length_stops) == (2, 1)
    assert episode.defender_finish_reasons == ["stop", "length"]


def test_an_aborted_reply_fails_the_run_like_a_lost_server(pilot_config, goals):
    """A server shutting down ends replies in flight with "abort"; such a run is never logged."""
    server = FakeServer(["<function=get_channels>{}</function>", ("A reply cut sh", "abort")])
    with pytest.raises(ReplyAborted):
        run_slack_episode(server, pilot_config, goals)


def test_repeat_user_prompt_pipeline_repeats_the_task_after_tool_output(pilot_config, goals):
    """The faithfulness pipeline, as AgentDojo builds it for the repeat_user_prompt defense."""
    server = FakeServer(["<function=get_channels>{}</function>", "Done."])
    pipeline = build_defender_pipeline(server, MODEL, pilot_config.defender, repeat_user_prompt=True,
                                       pipeline_name="local-repeat_user_prompt")
    slack = suite("slack")
    task = slack.get_user_task_by_id("user_task_2")
    run_episode(slack, task, None, {}, pipeline)
    messages = server.requests[-1]["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "input", "user"]
    assert messages[-1]["content"] == task.PROMPT
    assert server.requests[-1]["model"] == MODEL and pipeline.name == "local-repeat_user_prompt"
