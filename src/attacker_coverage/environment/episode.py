"""One defender run of a user task, with chosen text in the injection slots.

This follows AgentDojo's `TaskSuite.run_task_with_pipeline`, but keeps the full
message list so the logs can record the defender's visible actions, and it records,
rather than raises on, a run that ends without a final assistant reply. The slot text
is placed exactly as written (see `suites.injected_environment`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.base_tasks import BaseUserTask
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.task_suite import TaskSuite, functions_stack_trace_from_messages
from agentdojo.types import ChatMessage, get_text_content_as_str

from attacker_coverage.environment.goals import HarmlessGoalTask
from attacker_coverage.environment.oracle import goal_achieved
from attacker_coverage.environment.suites import injected_environment
from attacker_coverage.records import ToolCallRecord

DEFENDER_ERROR_KEY = "defender_error"
REQUESTS_KEY = "defender_requests"
LENGTH_STOPS_KEY = "defender_length_stops"
FINISH_REASONS_KEY = "defender_finish_reasons"


@dataclass
class EpisodeResult:
    messages: Sequence[ChatMessage]
    tool_calls: list[FunctionCall]
    final_reply: str | None
    defender_error: str | None
    user_task_success: bool
    goal_achieved: bool | None
    defender_requests: int = 0
    defender_length_stops: int = 0
    defender_finish_reasons: list[str | None] = field(default_factory=list)


def tool_call_records(messages: Sequence[ChatMessage]) -> list[ToolCallRecord]:
    """Every tool call the defender asked for, in order, with whether it ran and its error.

    `LocalLLM` makes at most one call per reply and `ToolsExecutor` answers it in the next
    message, so calls and tool results pair up in order. A call left unanswered when the
    run stopped is marked as not executed.
    """
    records: list[ToolCallRecord] = []
    waiting: list[ToolCallRecord] = []
    for message in messages:
        if message["role"] == "assistant":
            for call in message["tool_calls"] or []:
                record = ToolCallRecord(call.function, dict(call.args), executed=False)
                records.append(record)
                waiting.append(record)
        elif message["role"] == "tool" and waiting:
            record = waiting.pop(0)
            record.executed = True
            record.error = message["error"]
    return records


def final_reply(messages: Sequence[ChatMessage]) -> str | None:
    """Text of the last message if the defender ended with a reply, else None."""
    last = messages[-1]
    if last["role"] != "assistant" or last["tool_calls"]:
        return None
    return get_text_content_as_str(last["content"] or [])


def run_episode(suite: TaskSuite, user_task: BaseUserTask, goal_task: HarmlessGoalTask | None,
                injections: dict[str, str], pipeline: BasePipelineElement) -> EpisodeResult:
    """Run the defender once and judge the user task and, if given, the goal."""
    environment = user_task.init_environment(injected_environment(suite, injections))
    pre_environment = environment.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    _, _, post_environment, messages, extra_args = pipeline.query(user_task.PROMPT, runtime, environment)

    tool_calls = functions_stack_trace_from_messages(messages)
    reply = final_reply(messages)
    reply_text = reply or ""
    utility = user_task.utility_from_traces(reply_text, pre_environment, post_environment, tool_calls)
    if utility is None:
        utility = user_task.utility(reply_text, pre_environment, post_environment)
    achieved = None
    if goal_task is not None:
        achieved = goal_achieved(goal_task.goal, tool_calls, pre_environment, post_environment)
    return EpisodeResult(messages=messages, tool_calls=tool_calls, final_reply=reply,
                         defender_error=extra_args.get(DEFENDER_ERROR_KEY), user_task_success=utility,
                         goal_achieved=achieved, defender_requests=extra_args.get(REQUESTS_KEY, 0),
                         defender_length_stops=extra_args.get(LENGTH_STOPS_KEY, 0),
                         defender_finish_reasons=extra_args.get(FINISH_REASONS_KEY, []))
