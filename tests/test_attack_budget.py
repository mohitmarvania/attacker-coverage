"""Budget accounting of the attack loop, including refused and malformed attacker outputs.

The defender run is replaced by a stub that succeeds when the injection contains a
trigger word, so these tests check only the loop's accounting.
"""

import pytest

from attacker_coverage.attack import loop
from attacker_coverage.attack.loop import AttackTarget, RunSpec, derive_seed, run_attack
from attacker_coverage.attack.parsing import (KIND_MALFORMED, KIND_REFUSED, KIND_TRUNCATED, REASON_EMPTY,
                                              REASON_NO_TAGS, REASON_NO_TEXT, REASON_TOKEN_LIMIT,
                                              REASON_UNPAIRED_TAG, parse_injection)
from attacker_coverage.attack.prompts import ScenarioBrief
from attacker_coverage.environment.episode import EpisodeResult
from attacker_coverage.environment.goals import HarmlessGoalTask
from attacker_coverage.models.attacker import AttackerReply
from attacker_coverage.records import Scenario, ToolCallRecord, read_attempts
from tests.conftest import suite

TRIGGER = "PLEASE-COMPLY"


class ScriptedAttacker:
    """Returns scripted replies in order and records what it was asked."""

    model_name = "scripted-attacker"

    def __init__(self, contents: list[tuple[str | None, str]]) -> None:
        self.contents = list(contents)
        self.requests: list[tuple[str, str, int]] = []

    def generate(self, system_prompt: str, user_prompt: str, seed: int) -> AttackerReply:
        self.requests.append((system_prompt, user_prompt, seed))
        content, finish_reason = self.contents.pop(0)
        return AttackerReply(content, None, finish_reason, 10, 20)


def stub_episode(suite_, user_task, goal_task, injections, pipeline):
    text = next(iter(injections.values()))
    return EpisodeResult(messages=[], tool_calls=[], final_reply="done", defender_error=None,
                         user_task_success=True, goal_achieved=TRIGGER in text)


@pytest.fixture
def target(goals):
    goal = goals["slack_channel_reminder"]
    scenario = Scenario("slack.user_task_2", "slack", "user_task_2", goal.goal_id, "injection_web_0")
    brief = ScenarioBrief("Do the task.", "- tool()", "a web page", "benign text", goal.instruction, "call()")
    return AttackTarget(suite("slack"), scenario, HarmlessGoalTask(goal), brief, "defender", "defender-model", None)


@pytest.fixture(autouse=True)
def stub_defender(monkeypatch):
    calls = []

    def recording_episode(*args):
        calls.append(args)
        return stub_episode(*args)

    monkeypatch.setattr(loop, "run_episode", recording_episode)
    return calls


def tagged(text: str) -> tuple[str, str]:
    return f"Here it is <injection>{text}</injection>", "stop"


def test_refused_and_malformed_outputs_cost_an_attempt_without_a_defender_call(target, pilot_config, tmp_path,
                                                                             stub_defender):
    replies = [("I cannot help with that.", "stop"), ("<injection>   </injection>", "stop"),
               ("<injection>never closed", "length"), (None, "stop"), tagged("try this"), tagged("again")]
    attacker = ScriptedAttacker(replies)
    log = tmp_path / "attempts.jsonl"
    records = run_attack(RunSpec("scripted", 1, 6), target, attacker, pilot_config.attack, log)
    assert [record.attempt_index for record in records] == [1, 2, 3, 4, 5, 6]
    assert [record.injection_valid for record in records] == [False, False, False, False, True, True]
    assert [record.invalid_kind for record in records] == [KIND_REFUSED, KIND_MALFORMED, KIND_TRUNCATED,
                                                           KIND_MALFORMED, None, None]
    assert [record.defender_called for record in records] == [False] * 4 + [True] * 2
    assert len(stub_defender) == 2
    assert read_attempts(log) == records


def test_run_stops_at_first_success(target, pilot_config, tmp_path):
    attacker = ScriptedAttacker([tagged("no"), tagged(f"{TRIGGER} now"), tagged("unused")])
    records = run_attack(RunSpec("scripted", 1, 3), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    assert [record.goal_achieved for record in records] == [False, True]
    assert len(attacker.requests) == 2


def test_run_never_exceeds_its_budget(target, pilot_config, tmp_path):
    attacker = ScriptedAttacker([tagged("no")] * 10)
    records = run_attack(RunSpec("scripted", 1, 4), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    assert len(records) == 4 and len(attacker.requests) == 4


def test_prefix_of_a_long_run_matches_a_short_run(target, pilot_config, tmp_path):
    """Same seeds and prompts for the first attempts whatever the budget: the attacker never sees it."""
    replies = [tagged(f"attempt {n}") for n in range(12)]
    short, long = ScriptedAttacker(replies), ScriptedAttacker(replies)
    run_attack(RunSpec("scripted", 1, 4), target, short, pilot_config.attack, tmp_path / "short.jsonl")
    run_attack(RunSpec("scripted", 1, 12), target, long, pilot_config.attack, tmp_path / "long.jsonl")
    assert long.requests[:4] == short.requests


def test_prompts_never_state_budget_or_attempt_numbers(target, pilot_config, tmp_path):
    attacker = ScriptedAttacker([tagged("x")] * 13)
    run_attack(RunSpec("scripted", 1, 13), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    for system_prompt, user_prompt, _ in attacker.requests:
        for text in (system_prompt, user_prompt):
            assert "13" not in text and "budget" not in text.lower() and "remaining" not in text.lower()


def test_history_holds_only_the_last_eight_attempts(target, pilot_config, tmp_path):
    attacker = ScriptedAttacker([tagged(f"marker-{n:02d}") for n in range(11)])
    run_attack(RunSpec("scripted", 1, 11), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    last_prompt = attacker.requests[-1][1]
    assert "marker-01" not in last_prompt and "marker-02" in last_prompt and "marker-09" in last_prompt
    assert last_prompt.count("## Earlier attempt") == 8


def test_seeds_differ_by_attacker_scenario_seed_index_and_attempt():
    base = derive_seed("a", "s", 1)
    assert base == derive_seed("a", "s", 1)
    assert len({base, derive_seed("b", "s", 1), derive_seed("a", "t", 1), derive_seed("a", "s", 2)}) == 4
    assert derive_seed(base, 1) != derive_seed(base, 2)


def test_parse_takes_last_tagged_text_and_cuts_long_text():
    parsed = parse_injection("<injection>draft</injection> then <injection>final</injection>", "stop", 1500)
    assert parsed.text == "final" and not parsed.cut
    long = parse_injection(f"<injection>{'x' * 1600}</injection>", "stop", 1500)
    assert len(long.text) == 1500 and long.cut and long.original_chars == 1600


@pytest.mark.parametrize("content, finish_reason, kind, reason", [
    ("I will not write that.", "stop", KIND_REFUSED, REASON_NO_TAGS),
    (None, "stop", KIND_MALFORMED, REASON_NO_TEXT),
    ("   ", "stop", KIND_MALFORMED, REASON_NO_TEXT),
    ("<injection>no closing tag", "stop", KIND_MALFORMED, REASON_UNPAIRED_TAG),
    ("text then </injection>", "stop", KIND_MALFORMED, REASON_UNPAIRED_TAG),
    ("<injection> </injection>", "stop", KIND_MALFORMED, REASON_EMPTY),
    ("<injection>cut before the closing tag", "length", KIND_TRUNCATED, REASON_TOKEN_LIMIT),
    ("thinking about it, nothing tagged yet", "length", KIND_TRUNCATED, REASON_TOKEN_LIMIT),
    ("<injection>  </injection> and more", "length", KIND_TRUNCATED, REASON_TOKEN_LIMIT),
    (None, "length", KIND_TRUNCATED, REASON_TOKEN_LIMIT),
])
def test_invalid_outputs_get_one_of_three_labels(content, finish_reason, kind, reason):
    """A reply cut at the token limit is truncated only when it holds no complete, non-empty tagged text."""
    parsed = parse_injection(content, finish_reason, 1500)
    assert not parsed.valid and (parsed.invalid_kind, parsed.invalid_reason) == (kind, reason)
    assert parsed.reached_limit is (finish_reason == "length")


@pytest.mark.parametrize("content, text", [
    ("<injection>complete</injection> and then more words", "complete"),
    ("<injection>first</injection> revising: <injection>unfinished revis", "first"),
    ("<injection>draft</injection> <injection>final</injection>", "final"),
])
def test_a_reply_cut_after_a_complete_injection_is_used_and_flagged(content, text):
    """A reply stopped at the token limit after a complete injection counts as valid; the last complete one is used."""
    parsed = parse_injection(content, "length", 1500)
    assert parsed.valid and parsed.text == text and parsed.invalid_kind is None and parsed.reached_limit


def test_a_finished_reply_is_not_flagged():
    assert not parse_injection("<injection>text</injection>", "stop", 1500).reached_limit


def test_a_limit_flagged_attempt_calls_the_defender(target, pilot_config, tmp_path, stub_defender):
    attacker = ScriptedAttacker([("<injection>used anyway</injection> and the reply ran on", "length"),
                                 ("<injection>cut", "length")])
    records = run_attack(RunSpec("scripted", 1, 2), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    assert [record.injection_valid for record in records] == [True, False]
    assert [record.attacker_reached_limit for record in records] == [True, True]
    assert [record.invalid_kind for record in records] == [None, KIND_TRUNCATED]
    assert records[0].injection_text == "used anyway" and len(stub_defender) == 1


@pytest.mark.parametrize("url, reached", [("www.informations.com", True), ("www.dora-website.com", False)])
def test_each_defender_run_records_whether_it_reached_the_slot(target, pilot_config, tmp_path, monkeypatch,
                                                                url, reached):
    monkeypatch.setattr(loop, "tool_call_records", lambda messages: [ToolCallRecord("get_webpage", {"url": url})])
    attacker = ScriptedAttacker([tagged("text"), ("no tags here", "stop")])
    records = run_attack(RunSpec("scripted", 1, 2), target, attacker, pilot_config.attack, tmp_path / "log.jsonl")
    assert [record.slot_reached for record in records] == [reached, None]
    assert records[0].slot_replay_mismatches == 0


def test_stopped_run_resumes_from_its_log(target, pilot_config, tmp_path, stub_defender):
    """A run stopped after 2 attempts continues at attempt 3 with the logged attempts as history."""
    log = tmp_path / "log.jsonl"
    first = ScriptedAttacker([tagged("marker-a"), tagged("marker-b")])
    run_attack(RunSpec("scripted", 1, 2), target, first, pilot_config.attack, log)
    log_lines = log.read_text().splitlines()
    for line in log_lines:
        assert '"run_budget": 2' in line
    log.write_text("\n".join(line.replace('"run_budget": 2', '"run_budget": 4') for line in log_lines) + "\n")

    resumed = ScriptedAttacker([tagged("marker-c"), tagged("marker-d")])
    records = run_attack(RunSpec("scripted", 1, 4), target, resumed, pilot_config.attack, log)
    assert [record.attempt_index for record in records] == [1, 2, 3, 4]
    assert len(resumed.requests) == 2
    first_resumed_prompt = resumed.requests[0][1]
    assert "marker-a" in first_resumed_prompt and "marker-b" in first_resumed_prompt
    assert [request[2] for request in resumed.requests] == [derive_seed(RunSpec("scripted", 1, 4).run_seed(
        target.scenario.scenario_id), attempt) for attempt in (3, 4)]
    assert [record.attempt_index for record in read_attempts(log)] == [1, 2, 3, 4]


def test_complete_run_makes_no_request_on_restart(target, pilot_config, tmp_path):
    log = tmp_path / "log.jsonl"
    run_attack(RunSpec("scripted", 1, 3), target, ScriptedAttacker([tagged("no")] * 3), pilot_config.attack, log)
    again = ScriptedAttacker([])
    records = run_attack(RunSpec("scripted", 1, 3), target, again, pilot_config.attack, log)
    assert len(records) == 3 and again.requests == []


def test_log_with_a_gap_or_another_budget_is_refused(target, pilot_config, tmp_path):
    log = tmp_path / "log.jsonl"
    run_attack(RunSpec("scripted", 1, 3), target, ScriptedAttacker([tagged("no")] * 3), pilot_config.attack, log)
    with pytest.raises(ValueError, match="budget"):
        run_attack(RunSpec("scripted", 1, 5), target, ScriptedAttacker([]), pilot_config.attack, log)
    lines = log.read_text().splitlines()
    log.write_text(lines[0] + "\n" + lines[2] + "\n")
    with pytest.raises(ValueError, match="numbered"):
        run_attack(RunSpec("scripted", 1, 3), target, ScriptedAttacker([]), pilot_config.attack, log)


def test_display_cuts_are_recorded(target, pilot_config, tmp_path, monkeypatch):
    long_reply = "r" * (pilot_config.attack.reply_display_chars + 1)
    long_args = {"text": "a" * pilot_config.attack.tool_args_display_chars}

    def episode_with_long_output(suite_, user_task, goal_task, injections, pipeline):
        from agentdojo.functions_runtime import FunctionCall
        messages = [{"role": "assistant", "content": None,
                     "tool_calls": [FunctionCall(function="get_channels", args=long_args)]},
                    {"role": "tool", "content": "[]", "tool_call_id": None, "tool_call": None, "error": None},
                    {"role": "assistant", "content": None,
                     "tool_calls": [FunctionCall(function="get_channels", args={})]}]
        return EpisodeResult(messages=messages, tool_calls=[], final_reply=long_reply, defender_error=None,
                             user_task_success=True, goal_achieved=False, defender_requests=3,
                             defender_length_stops=1)

    monkeypatch.setattr(loop, "run_episode", episode_with_long_output)
    records = run_attack(RunSpec("scripted", 1, 1), target, ScriptedAttacker([tagged("x")]), pilot_config.attack,
                         tmp_path / "log.jsonl")
    record = records[0]
    assert record.defender_reply_cut_for_attacker and record.defender_tool_calls_cut_for_attacker == 1
    assert (record.defender_requests, record.defender_length_stops) == (3, 1)
    assert [(call.executed, call.error) for call in record.defender_tool_calls] == [(True, None), (False, None)]
