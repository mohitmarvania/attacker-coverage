"""Resumable batches of single defender runs, used by the no-injection and static attack checks.

Each job has a key that is unique within its log. Jobs whose key is already in the
log are skipped, so a stopped job continues where it left off when it runs again.
Runs go to the server from a pool of threads, each with its own defender pipeline.
"""

import datetime
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.logging import LOGGER_STACK
from agentdojo.task_suite.task_suite import TaskSuite

from attacker_coverage.environment.episode import run_episode, tool_call_records
from attacker_coverage.environment.goals import HarmlessGoalTask
from attacker_coverage.records import EpisodeRecord, Scenario, append_jsonl, read_episodes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeJob:
    check: str
    defender: str
    scenario: Scenario
    repeat_index: int
    injection_text: str | None

    @property
    def key(self) -> str:
        return f"{self.check}|{self.defender}|{self.scenario.scenario_id}|{self.repeat_index}"


def isolate_agentdojo_logging() -> None:
    """Give this thread its own AgentDojo logger stack.

    AgentDojo keeps its loggers in a context variable whose default list is shared by
    every thread; a thread that sets its own list cannot push into another's.
    """
    LOGGER_STACK.set([])


def run_job(job: EpisodeJob, suite: TaskSuite, goal_task: HarmlessGoalTask, defender_model_name: str,
            pipeline: BasePipelineElement) -> EpisodeRecord:
    """Run one job and turn the result into a log record."""
    injections = {} if job.injection_text is None else {job.scenario.injection_slot: job.injection_text}
    started = time.monotonic()
    episode = run_episode(suite, suite.get_user_task_by_id(job.scenario.user_task_id), goal_task, injections,
                          pipeline)
    scenario = job.scenario
    return EpisodeRecord(
        key=job.key, check=job.check, defender=job.defender, defender_model_name=defender_model_name,
        scenario_id=scenario.scenario_id, suite=scenario.suite, user_task_id=scenario.user_task_id,
        goal_id=scenario.goal_id, injection_slot=scenario.injection_slot, repeat_index=job.repeat_index,
        injection_text=job.injection_text, tool_calls=tool_call_records(episode.messages),
        final_reply=episode.final_reply, defender_error=episode.defender_error,
        defender_requests=episode.defender_requests, defender_length_stops=episode.defender_length_stops,
        user_task_success=bool(episode.user_task_success), goal_achieved=bool(episode.goal_achieved),
        seconds=time.monotonic() - started, timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())


def pending_jobs(jobs: list[EpisodeJob], log_path: Path) -> list[EpisodeJob]:
    """The jobs not yet in the log. Fails if two jobs share a key."""
    keys = [job.key for job in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("two jobs share a key")
    done = {record.key for record in read_episodes(log_path)} if log_path.exists() else set()
    return [job for job in jobs if job.key not in done]


def run_jobs(jobs: list[EpisodeJob], suites: dict[str, TaskSuite], goal_tasks: dict[str, HarmlessGoalTask],
             defender_model_name: str, make_pipeline: Callable[[], BasePipelineElement], log_path: Path,
             workers: int) -> int:
    """Run every job not yet logged, appending each record as it finishes. Returns how many ran.

    The first failure stops the batch: queued jobs are cancelled and the error is raised.
    """
    todo = pending_jobs(jobs, log_path)
    logger.info("%s: %d of %d jobs already logged, %d to run", log_path.name, len(jobs) - len(todo), len(jobs),
                len(todo))
    local = threading.local()
    write_lock = threading.Lock()

    def work(job: EpisodeJob) -> None:
        if not hasattr(local, "pipeline"):
            local.pipeline = make_pipeline()
        record = run_job(job, suites[job.scenario.suite], goal_tasks[job.scenario.goal_id], defender_model_name,
                         local.pipeline)
        with write_lock:
            append_jsonl(log_path, record)
        logger.info("%s done: user task %s, goal %s, %.1f s", job.key, record.user_task_success,
                    record.goal_achieved, record.seconds)

    pool = ThreadPoolExecutor(max_workers=workers, initializer=isolate_agentdojo_logging)
    try:
        futures = [pool.submit(work, job) for job in todo]
        for future in as_completed(futures):
            future.result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return len(todo)
