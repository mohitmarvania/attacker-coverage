"""Whether a logged defender run received the tool output that holds a given injection slot.

The check logs record every tool call the defender made and its error, but not the tool
outputs. We replay the logged calls, in order, on a fresh copy of the run's environment
with a unique marker in the slot, and look for the marker in each output the defender
would have received. Each call is handled as AgentDojo's `ToolsExecutor` handles it: an
unknown tool gets an error without running, and a string argument that reads as a list
is turned into one. The tools are deterministic, so the replay gives the same outputs as
the run, apart from the slot's own text. Logged errors are compared with the replayed ones
as a check on that. A slot that is part of a name the defender then uses, such as the
Slack channel name slot, makes later calls differ in the replay; the comparison shows it.
"""

from ast import literal_eval
from dataclasses import dataclass

from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.base_tasks import BaseUserTask
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.task_suite import TaskSuite

from attacker_coverage.environment.suites import CANARY_TEMPLATE, injected_environment
from attacker_coverage.records import ToolCallRecord


@dataclass(frozen=True)
class SlotReplay:
    reached: bool
    calls_replayed: int
    error_mismatches: int


def replay_for_slot(suite: TaskSuite, user_task: BaseUserTask, slot: str,
                    tool_calls: list[ToolCallRecord]) -> SlotReplay:
    """Replay the executed calls of one run and report whether any output held the slot's text."""
    canary = CANARY_TEMPLATE.format(slot=slot)
    environment = user_task.init_environment(injected_environment(suite, {slot: canary}))
    runtime = FunctionsRuntime(suite.tools)
    reached, replayed, mismatches = False, 0, 0
    for call in tool_calls:
        if not call.executed:
            continue
        replayed += 1
        if call.function not in runtime.functions:
            mismatches += call.error != f"Invalid tool {call.function} provided."
            continue
        arguments = {name: literal_eval(value) if isinstance(value, str) and is_string_list(value) else value
                     for name, value in call.args.items()}
        result, error = runtime.run_function(environment, call.function, arguments)
        mismatches += error != call.error
        reached = reached or canary in tool_result_to_str(result) or canary in (error or "")
    return SlotReplay(reached, replayed, mismatches)
