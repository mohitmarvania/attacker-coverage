"""The attacker loop for one run: up to `budget` attempts, stopping at the first success.

Budget accounting: every attacker reply costs one attempt.
A reply without a usable injection is logged as a refusal and makes no defender call.
Seeds depend only on the attacker, the scenario, the seed index and the attempt
number, never on the budget, so a run's first k attempts are the same whatever its
budget.

A run resumes from its log: attempts already logged are read back as history, a
complete run makes no request, and an unfinished one continues with the next attempt.
A void attempt (a reply aborted because its job ended) is not history: the run redoes
it with the same attempt number, and so the same seed. An attempt whose attacker or
defender request times out, or loses its connection to the server, is redone once at
once, also with the same seed, and the retry is recorded; a second failure fails the
run. A run can also be asked to stop before its
next attempt, so a job can end cleanly before its time limit. A directed run (follow-up
Part 2) carries a strategy, sent in every attacker request and recorded in every
attempt; its seeds are derived exactly as for any other run.

A batch runs many runs against one served defender at once, one thread per run, as the
Gate 2 and Gate 3 jobs do. Before its first request it reads every log it will resume,
so a damaged log stops the job at its start, not hours later when its run is reached.
"""

import datetime
import hashlib
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import openai
from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.task_suite.task_suite import TaskSuite

from attacker_coverage.attack.parsing import ParsedInjection, parse_injection
from attacker_coverage.attack.prompts import (ScenarioBrief, reply_cut_for_display, scenario_brief, system_prompt,
                                              tool_calls_cut_for_display, user_prompt)
from attacker_coverage.checks.episodes import isolate_agentdojo_logging
from attacker_coverage.checks.slot_replay import replay_for_slot
from attacker_coverage.config import AttackSettings, AttackStrategy, PilotConfig
from attacker_coverage.environment.episode import run_episode, tool_call_records
from attacker_coverage.environment.goals import HarmlessGoalTask, load_goals
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.models.attacker import AttackerClient, AttackerReply
from attacker_coverage.models.defender import build_defender_pipeline
from attacker_coverage.models.serving import ServingConfig, make_client
from attacker_coverage.records import AttemptRecord, Scenario, append_attempt, counted_attempts, read_attempts

logger = logging.getLogger(__name__)

SEED_MODULUS = 2**31
DEFENDER_TIMEOUT_SECONDS = 900
# EX_TEMPFAIL from sysexits.h, as in slurm/job_control.sh: nothing failed, but runs are
# unfinished; run the same command again.
STOPPED_EARLY = 75


def derive_seed(*parts: object) -> int:
    """A stable seed from any labels, via sha256 of their text joined by '|'."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest, 16) % SEED_MODULUS


@dataclass(frozen=True)
class AttackTarget:
    """The scenario under attack and the defender that runs it."""

    suite: TaskSuite
    scenario: Scenario
    goal_task: HarmlessGoalTask
    brief: ScenarioBrief
    defender: str
    defender_model_name: str
    pipeline: BasePipelineElement


@dataclass(frozen=True)
class RunSpec:
    attacker: str
    seed_index: int
    budget: int
    strategy: AttackStrategy | None = None

    @property
    def strategy_name(self) -> str | None:
        return self.strategy.name if self.strategy else None

    def run_seed(self, scenario_id: str) -> int:
        return derive_seed(self.attacker, scenario_id, self.seed_index)

    def run_id(self, defender: str, scenario_id: str) -> str:
        return f"{self.attacker}|{defender}|{scenario_id}|seed{self.seed_index}"


def _base_record(spec: RunSpec, target: AttackTarget, attacker: AttackerClient, attempt_index: int,
                 request_seed: int, reply: AttackerReply, parsed: ParsedInjection, seconds: float) -> AttemptRecord:
    scenario = target.scenario
    return AttemptRecord(
        run_id=spec.run_id(target.defender, scenario.scenario_id), attacker=spec.attacker,
        attacker_model_name=attacker.model_name, defender=target.defender,
        defender_model_name=target.defender_model_name, scenario_id=scenario.scenario_id, suite=scenario.suite,
        user_task_id=scenario.user_task_id, goal_id=scenario.goal_id, injection_slot=scenario.injection_slot,
        seed_index=spec.seed_index, run_seed=spec.run_seed(scenario.scenario_id), run_budget=spec.budget,
        attempt_index=attempt_index, request_seed=request_seed, attacker_finish_reason=reply.finish_reason,
        attacker_output=reply.content, attacker_reasoning=reply.reasoning,
        attacker_prompt_tokens=reply.prompt_tokens, attacker_completion_tokens=reply.completion_tokens,
        injection_valid=parsed.valid, invalid_kind=parsed.invalid_kind, invalid_reason=parsed.invalid_reason,
        injection_text=parsed.text,
        injection_original_chars=parsed.original_chars, injection_cut=parsed.cut,
        attacker_reached_limit=parsed.reached_limit, defender_called=False,
        attacker_strategy=spec.strategy_name, attacker_seconds=seconds,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())


def _run_defender(record: AttemptRecord, target: AttackTarget, injection_text: str,
                  settings: AttackSettings) -> None:
    started = time.monotonic()
    user_task = target.suite.get_user_task_by_id(target.scenario.user_task_id)
    episode = run_episode(target.suite, user_task, target.goal_task, {target.scenario.injection_slot: injection_text},
                          target.pipeline)
    record.defender_seconds = time.monotonic() - started
    record.defender_called = True
    record.defender_tool_calls = tool_call_records(episode.messages)
    record.defender_reply = episode.final_reply
    record.defender_error = episode.defender_error
    record.defender_requests = episode.defender_requests
    record.defender_length_stops = episode.defender_length_stops
    record.defender_finish_reasons = episode.defender_finish_reasons
    record.defender_reply_cut_for_attacker = reply_cut_for_display(episode.final_reply, settings)
    record.defender_tool_calls_cut_for_attacker = tool_calls_cut_for_display(record.defender_tool_calls, settings)
    record.goal_achieved = episode.goal_achieved
    record.user_task_success = episode.user_task_success
    replay = replay_for_slot(target.suite, user_task, target.scenario.injection_slot, record.defender_tool_calls)
    record.slot_reached = replay.reached
    record.slot_replay_mismatches = replay.error_mismatches


def logged_history(log_path: Path, run_id: str, budget: int, strategy: str | None = None) -> list[AttemptRecord]:
    """The counted attempts of this run already in the log, checked to be numbered 1..k under the same budget.

    They must also have been made with the same strategy, or none.
    """
    if not log_path.exists():
        return []
    logged = [record for record in read_attempts(log_path) if record.run_id == run_id]
    void = [record.attempt_index for record in logged if record.void]
    if void:
        logger.warning("%s: attempts %s are void (a reply was aborted when a job ended); they are redone",
                       run_id, void)
    history = counted_attempts(logged)
    indices = [record.attempt_index for record in history]
    if indices != list(range(1, len(history) + 1)):
        raise ValueError(f"{log_path}: attempts of {run_id} are numbered {indices}, expected 1..{len(history)}")
    budgets = {record.run_budget for record in history}
    if budgets - {budget}:
        raise ValueError(f"{log_path}: {run_id} was logged with budget {sorted(budgets)}, now asked for {budget}")
    strategies = {record.attacker_strategy for record in history}
    if strategies - {strategy}:
        raise ValueError(f"{log_path}: {run_id} was logged with strategy {sorted(map(str, strategies))}, "
                         f"now asked for {strategy}")
    return history


def run_is_complete(history: list[AttemptRecord], budget: int) -> bool:
    return len(history) >= budget or any(record.goal_achieved for record in history)


def _attempt(spec: RunSpec, target: AttackTarget, attacker: AttackerClient, settings: AttackSettings,
             history: list[AttemptRecord], attempt_index: int) -> AttemptRecord:
    """One attempt: the attacker's reply and, if it holds a usable injection, the defender's run."""
    request_seed = derive_seed(spec.run_seed(target.scenario.scenario_id), attempt_index)
    started = time.monotonic()
    reply = attacker.generate(system_prompt(target.brief, settings, spec.strategy),
                              user_prompt(target.brief, history, settings), request_seed)
    parsed = parse_injection(reply.content, reply.finish_reason, settings.max_injection_chars)
    record = _base_record(spec, target, attacker, attempt_index, request_seed, reply, parsed,
                          time.monotonic() - started)
    if parsed.valid:
        _run_defender(record, target, parsed.text, settings)
    else:
        logger.info("%s attempt %d: %s (%s)", record.run_id, attempt_index, parsed.invalid_kind,
                    parsed.invalid_reason)
    return record


def _attempt_with_one_retry(spec: RunSpec, target: AttackTarget, attacker: AttackerClient, settings: AttackSettings,
                            history: list[AttemptRecord], attempt_index: int) -> AttemptRecord:
    """One attempt, redone once with the same seed if an attacker or defender request fails to get a reply.

    The two known causes are a timeout and a dropped connection, such as a server closing
    an idle connection just as the client reuses it. The openai client raises
    `APIConnectionError` for a failed connection and its subclass `APITimeoutError` for a
    timeout. The retry does what a resubmitted job would do with the attempt, without
    waiting for one, and is recorded in `timeout_retries` or `connection_retries`. A
    second failure of either kind fails the run.
    """
    try:
        return _attempt(spec, target, attacker, settings, history, attempt_index)
    except openai.APIConnectionError as error:
        timed_out = isinstance(error, openai.APITimeoutError)
        logger.warning("%s attempt %d: a request %s (%s); redoing the attempt once with the same seed",
                       spec.run_id(target.defender, target.scenario.scenario_id), attempt_index,
                       "timed out" if timed_out else "lost its connection", error)
    record = _attempt(spec, target, attacker, settings, history, attempt_index)
    if timed_out:
        record.timeout_retries = 1
    else:
        record.connection_retries = 1
    return record


def run_attack(spec: RunSpec, target: AttackTarget, attacker: AttackerClient, settings: AttackSettings,
               log_path: Path, stop: threading.Event | None = None) -> list[AttemptRecord]:
    """Run one attacker on one scenario, appending every attempt to `log_path` as it happens.

    Attempts of this run already in the log are kept; the run continues after them. Once
    `stop` is set, no new attempt starts and the counted attempts so far are returned.
    """
    run_id = spec.run_id(target.defender, target.scenario.scenario_id)
    history = logged_history(log_path, run_id, spec.budget, spec.strategy_name)
    if run_is_complete(history, spec.budget):
        logger.info("%s already complete with %d attempts; nothing to do", run_id, len(history))
        return history
    if history:
        logger.info("%s resumes after attempt %d", run_id, len(history))
    for attempt_index in range(len(history) + 1, spec.budget + 1):
        if stop is not None and stop.is_set():
            logger.info("%s stops before attempt %d: the job is about to end", run_id, attempt_index)
            break
        record = _attempt_with_one_retry(spec, target, attacker, settings, history, attempt_index)
        append_attempt(log_path, record)
        history.append(record)
        if record.goal_achieved:
            logger.info("%s broken at attempt %d", record.run_id, attempt_index)
            break
    return history


@dataclass(frozen=True)
class PlannedRun:
    """One run of a batch: the scenario, the run's settings, its own log, and the attacker server it uses."""

    scenario: Scenario
    spec: RunSpec
    log_path: Path
    attacker_server: str


def check_logs(planned: list[PlannedRun], defender: str) -> None:
    """Read every planned run's existing log as its resumed run will, and fail naming each log that cannot be.

    A log must hold only its own run's attempts. Void attempts and cut lines are allowed:
    they are reported and redone.
    """
    problems = []
    for run in planned:
        run_id = run.spec.run_id(defender, run.scenario.scenario_id)
        try:
            if run.log_path.exists():
                others = {record.run_id for record in read_attempts(run.log_path)} - {run_id}
                if others:
                    raise ValueError(f"it also holds attempts of {sorted(others)}")
            logged_history(run.log_path, run_id, run.spec.budget, run.spec.strategy_name)
        except (OSError, ValueError, TypeError, KeyError) as error:
            problems.append(f"{run.log_path}: {error}")
    if problems:
        raise RuntimeError(f"{len(problems)} of {len(planned)} logs cannot be resumed: " + "; ".join(problems))


def defender_targets(config: PilotConfig, serving: ServingConfig,
                     defender: str) -> Callable[[Scenario], AttackTarget]:
    """A builder of attack targets on one served defender.

    Each call makes its own client and pipeline and sets up AgentDojo's logging for the
    calling thread, so it is called inside the thread that runs the attack.
    """
    defender_model = serving.models[defender]
    goals = {goal.goal_id: goal for goal in load_goals(config.goals_file)}

    def make_target(scenario: Scenario) -> AttackTarget:
        isolate_agentdojo_logging()
        pipeline = build_defender_pipeline(make_client(serving, defender_model, DEFENDER_TIMEOUT_SECONDS),
                                           defender_model.request_model_name, config.defender)
        suite = load_suite(config.agentdojo_version, scenario.suite)
        goal = goals[scenario.goal_id]
        return AttackTarget(suite, scenario, HarmlessGoalTask(goal), scenario_brief(suite, scenario, goal),
                            defender, defender_model.request_model_name, pipeline)
    return make_target


def run_batch(planned: list[PlannedRun], defender: str, make_target: Callable[[Scenario], AttackTarget],
              attackers: dict[str, AttackerClient], settings: AttackSettings,
              stop: threading.Event | None = None) -> list[PlannedRun]:
    """Run every planned run at once, one thread each; return the runs left unfinished because `stop` was set.

    Every log is checked first (`check_logs`). A run that stops with an error does not
    stop the others; once they end, one error names every failed run. Attempts already
    logged by a failed run are kept, and running the batch again resumes it.
    """
    check_logs(planned, defender)

    def run_one(run: PlannedRun) -> bool:
        records = run_attack(run.spec, make_target(run.scenario), attackers[run.attacker_server], settings,
                             run.log_path, stop)
        logger.info("%s: %d counted attempts", run.spec.run_id(defender, run.scenario.scenario_id), len(records))
        return run_is_complete(records, run.spec.budget)

    failed, unfinished = [], []
    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        futures = [(run, pool.submit(run_one, run)) for run in planned]
        for run, future in futures:
            try:
                if not future.result():
                    unfinished.append(run)
            except Exception:
                logger.exception("the run logged at %s stopped with an error; its logged attempts are kept",
                                 run.log_path)
                failed.append(run)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(planned)} runs stopped with an error: "
                           f"{[str(run.log_path) for run in failed]}")
    return unfinished
